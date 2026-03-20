from . import BaseActor
from lib.utils.misc import NestedTensor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
from lib.utils.merge import merge_template_search
from ...utils.heapmap_utils import generate_heatmap
from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate


def _corrupt_feat(feat, noise_std=0.3, drop_prob=0.15):
    """Add Gaussian noise + random token dropout to corrupt a feature."""
    feat = feat + torch.randn_like(feat) * noise_std
    mask = (torch.rand(feat.shape[0], feat.shape[1], 1,
                       device=feat.device) > drop_prob).float()
    return feat * mask


class GAFTrackActor(BaseActor):
    """
    Training actor for GAFTrack.

    Handles the forward pass and multi-task loss computation:
      1. Localisation losses: GIoU, L1, Focal (heatmap)
      2. GAFM auxiliary losses that guide gate learning:
         - Entropy loss   : encourages balanced gate weights (avoids mode collapse)
         - Balance loss   : penalises extreme dominance (weight > 0.7)
         - Contrastive loss: corrupts one modality; gate should down-weight it
    """

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize  # batch size
        self.cfg = cfg

    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'template', 'search', 'gt_bbox'.
            template_images: (N_t, batch, 3, H, W)
            search_images: (N_s, batch, 3, H, W)
        returns:
            loss    - the training loss
            status  -  dict containing detailed losses
        """
        # forward pass
        out_dict = self.forward_pass(data)

        # compute losses
        loss, status = self.compute_losses(out_dict, data['visible'])

        return loss, status

    def forward_pass(self, data):
        # currently only support 1 template and 1 search region
        assert len(data['visible']['template_images']) == 1
        assert len(data['visible']['search_images']) == 1 or len(data['visible']['search_images']) == 2

        template_img_v = data['visible']['template_images'][0].view(-1, *data['visible']['template_images'].shape[2:])  # (batch, 3, 128, 128)
        template_img_i = data['infrared']['template_images'][0].view(-1, *data['infrared']['template_images'].shape[2:])  # (batch, 3, 128, 128)        
        
        search_img_v = data['visible']['search_images'][0].view(-1, *data['visible']['search_images'].shape[2:])  # (batch, 3, 320, 320)
        search_img_i = data['infrared']['search_images'][0].view(-1, *data['infrared']['search_images'].shape[2:])  # (batch, 3, 320, 320)
        search_img_v_last = data['visible']['search_images'][1].view(-1, *data['visible']['search_images'].shape[2:])  # (batch, 3, 320, 320)
        search_img_i_last = data['infrared']['search_images'][1].view(-1, *data['infrared']['search_images'].shape[2:])  # (batch, 3, 320, 320)

        box_mask_z = None
        ce_keep_rate = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            box_mask_z = generate_mask_cond(self.cfg, template_img_v.shape[0], template_img_v.device,
                                            data['visible']['template_anno'][0])

            ce_start_epoch = self.cfg.TRAIN.CE_START_EPOCH
            ce_warm_epoch = self.cfg.TRAIN.CE_WARM_EPOCH
            ce_keep_rate = adjust_keep_rate(data['epoch'], warmup_epochs=ce_start_epoch,
                                                total_epochs=ce_start_epoch + ce_warm_epoch,
                                                ITERS_PER_EPOCH=1,
                                                base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])

        out_dict = self.net(template=[template_img_v, template_img_i],
                            search=[search_img_v, search_img_i, search_img_v_last, search_img_i_last],
                            ce_template_mask=box_mask_z,
                            ce_keep_rate=ce_keep_rate,
                            return_last_attn=False)

        return out_dict

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        # gt gaussian map
        gt_bbox = gt_dict['search_anno'][0]  # (batch, 4) (x1,y1,w,h)
        gt_gaussian_maps = generate_heatmap([gt_dict['search_anno'][0]], self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)

        # Get boxes
        pred_boxes = pred_dict['pred_boxes']
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        num_queries = pred_boxes.size(1)
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(min=0.0, max=1.0)

        # compute giou and iou
        try:
            giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)
        except:
            giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()
        # compute l1 loss
        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)
        # compute location loss
        if 'score_map' in pred_dict:
            location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)

        loss = (self.loss_weight['giou'] * giou_loss
                + self.loss_weight['l1'] * l1_loss
                + self.loss_weight['focal'] * location_loss)

        # ---- GAFM auxiliary losses -----------------------------------
        loss_gate_contrast = torch.tensor(0.0, device=loss.device)
        loss_gate_entropy  = torch.tensor(0.0, device=loss.device)
        loss_gate_balance  = torch.tensor(0.0, device=loss.device)
        mean_rgb_weight = 0.5
        mean_tir_weight = 0.5

        if 'gate_weights' in pred_dict:
            gate_weights = pred_dict['gate_weights']   # (B, 2)
            mean_rgb_weight = gate_weights[:, 0].mean().item()
            mean_tir_weight = gate_weights[:, 1].mean().item()

            # entropy-based losses
            entropy = -(gate_weights * torch.log(gate_weights + 1e-8)).sum(dim=-1)
            loss_gate_entropy = -entropy.mean()   # maximise entropy → balanced weights
            loss_gate_balance = torch.relu(gate_weights - 0.7).sum(dim=-1).mean()

            # contrastive loss: corrupt one modality, gate should down-weight it
            if 'backbone_feat' in pred_dict:
                backbone_feat = pred_dict['backbone_feat']
                num_template_token = 64
                num_search_token = 256
                rgb_feat = backbone_feat[:, num_template_token:num_template_token + num_search_token, :].detach()
                tir_feat = backbone_feat[:, -num_search_token:, :].detach()

                B, device = rgb_feat.shape[0], rgb_feat.device
                corrupt_which = torch.randint(0, 2, (B,), device=device)
                rgb_c = rgb_feat.clone()
                tir_c = tir_feat.clone()
                idx_rgb = corrupt_which == 0
                idx_tir = corrupt_which == 1
                if idx_rgb.any():
                    rgb_c[idx_rgb] = _corrupt_feat(
                        rgb_c[idx_rgb],
                        self.cfg.TRAIN.GATE_CONTRAST_NOISE_STD,
                        self.cfg.TRAIN.GATE_CONTRAST_DROP_PROB)
                if idx_tir.any():
                    tir_c[idx_tir] = _corrupt_feat(
                        tir_c[idx_tir],
                        self.cfg.TRAIN.GATE_CONTRAST_NOISE_STD,
                        self.cfg.TRAIN.GATE_CONTRAST_DROP_PROB)

                gafm = self.net.module.gafm if hasattr(self.net, 'module') else self.net.gafm
                gate_corrupt = gafm.compute_gate(rgb_c, tir_c)

                margin = self.cfg.TRAIN.GATE_CONTRAST_MARGIN
                gate_clean = gate_weights.detach()
                loss_rgb = torch.relu(gate_corrupt[:, 0] - gate_clean[:, 0] + margin)
                loss_tir = torch.relu(gate_corrupt[:, 1] - gate_clean[:, 1] + margin)
                loss_gate_contrast = (loss_rgb * idx_rgb.float() + loss_tir * idx_tir.float()).mean()

        total_loss = (loss
                      + self.cfg.TRAIN.GATE_CONTRAST_WEIGHT * loss_gate_contrast
                      + self.cfg.TRAIN.GATE_ENTROPY_WEIGHT  * loss_gate_entropy
                      + self.cfg.TRAIN.GATE_BALANCE_WEIGHT  * loss_gate_balance)

        if return_status:
            mean_iou = iou.detach().mean()
            status = {
                "Loss/total":         total_loss.item(),
                "Loss/giou":          giou_loss.item(),
                "Loss/l1":            l1_loss.item(),
                "Loss/location":      location_loss.item(),
                "Loss/gate_contrast": loss_gate_contrast.item(),
                "Loss/gate_entropy":  loss_gate_entropy.item(),
                "Loss/gate_balance":  loss_gate_balance.item(),
                "Gate/RGB":           mean_rgb_weight,
                "Gate/TIR":           mean_tir_weight,
                "IoU":                mean_iou.item(),
            }
            return total_loss, status
        else:
            return total_loss
