"""
GAFTrack: RGB-T Dual-Modal Tracker with Gated Adapter Fusion Module (GAFM).

Extends OSTrack (Ye et al., ECCV 2022) to support paired RGB + TIR inputs.
The core innovation is GAFM, which learns per-sample modality importance
weights and adapts each stream's features via lightweight LoRA-style residuals
before performing the weighted fusion.

Architecture overview:
  - Shared ViT-B/16 backbone processes RGB and TIR tokens in parallel
  - Template 128×128 → 64 patch tokens per modality
  - Search  256×256 → 256 patch tokens per modality
  - Backbone output: (B, 640, 768)
      = [64 RGB-template | 256 RGB-search | 64 TIR-template | 256 TIR-search]
  - GAFM fuses RGB-search (B,256,768) + TIR-search (B,256,768) → (B,256,768)
  - CENTER detection head predicts the target bounding box from the fused map
"""
import math
from operator import ipow
import os
from typing import List

import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones

from lib.models.layers.head import build_box_head, conv
from lib.models.layers.gated_adapter_fusion import GatedAdapterFusion
from lib.models.gaftrack.vit_gaftrack import vit_base_patch16_224_gaf
from lib.utils.box_ops import box_xyxy_to_cxcywh


class GAFTrack(nn.Module):
    """
    GAFTrack: RGB-T tracker with Gated Adapter Fusion built on OSTrack.

    Takes paired RGB and TIR template/search images, extracts dual-stream
    features with a shared ViT-B/16 backbone, fuses search-region features
    via GAFM, and predicts the target box through a CENTER detection head.
    """

    def __init__(self, transformer, box_head, aux_loss=False, head_type="CENTER",
                 gafm_cfg=None):
        """
        Args:
            transformer: shared ViT-B/16 dual-stream backbone
            box_head:    CENTER or CORNER detection head
            aux_loss:    whether to use auxiliary decoder losses
            head_type:   'CENTER' (default) or 'CORNER'
            gafm_cfg:    edict with GAFM hyperparams
                         (USE_GATE, USE_ADAPTER, REDUCTION, MIN_WEIGHT)
        """
        super().__init__()
        hidden_dim = transformer.embed_dim
        self.backbone = transformer

        # GAFM: the core contribution.
        # Learns per-sample modality weights (gate) and adapts each stream's
        # features via small bottleneck MLPs (adapters) before fusion.
        self.gafm = GatedAdapterFusion(
            dim=hidden_dim,
            reduction=gafm_cfg.REDUCTION if gafm_cfg else 4,
            min_weight=gafm_cfg.MIN_WEIGHT if gafm_cfg else 0.05,
            use_gate=gafm_cfg.USE_GATE if gafm_cfg else True,
            use_adapter=gafm_cfg.USE_ADAPTER if gafm_cfg else True,
        )
        self.box_head = box_head

        self.aux_loss = aux_loss
        self.head_type = head_type
        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)

    def forward(self, template: torch.Tensor,
                search: torch.Tensor,
                ce_template_mask=None,
                ce_keep_rate=None,
                return_last_attn=False,
                ):
        """
        Args:
            template: [z_rgb (B,3,128,128), z_tir (B,3,128,128)]
            search:   [x_rgb, x_tir, x_rgb_prev, x_tir_prev], each (B,3,256,256)
        Returns:
            dict: pred_boxes, score_map, gate_weights, backbone_feat, ...
        """
        x, aux_dict = self.backbone(z=template, x=search,
                                    ce_template_mask=ce_template_mask,
                                    ce_keep_rate=ce_keep_rate,
                                    return_last_attn=return_last_attn)

        # Use the final-layer features (backbone may return a list for multi-stage)
        feat_last = x
        if isinstance(x, list):
            feat_last = x[-1]
        out = self.forward_head(feat_last, None)

        out.update(aux_dict)
        out['backbone_feat'] = x  # retained for GAFM contrastive loss during training
        return out

    def forward_head(self, cat_feature, gt_score_map=None):
        """
        Slice search tokens by modality, fuse via GAFM, decode the bounding box.

        Backbone output token layout  (B, 640, 768):
            [0   : 64 ]  RGB template tokens
            [64  : 320]  RGB search tokens      ← enc_opt1
            [320 : 384]  TIR template tokens
            [384 : 640]  TIR search tokens      ← enc_opt2

        Args:
            cat_feature: (B, 640, 768)
        Returns:
            dict with prediction tensors and gate_weights (B, 2)
        """
        num_template_token = 64   # 128×128 image / 16×16 patch = 64 tokens
        num_search_token   = 256  # 256×256 image / 16×16 patch = 256 tokens

        # Extract per-modality search features
        enc_opt1 = cat_feature[:, num_template_token:num_template_token + num_search_token, :]  # RGB search (B, 256, C)
        enc_opt2 = cat_feature[:, -num_search_token:, :]                                        # TIR search (B, 256, C)

        # GAFM: adaptive modality fusion → fused (B, 256, C), gate_weights (B, 2)
        fused, gate_weights = self.gafm(enc_opt1, enc_opt2)

        bs = fused.shape[0]
        # Reshape token sequence → 2-D spatial feature map for conv head
        opt_feat = fused.permute(0, 2, 1).contiguous()            # (B, C, 256)
        opt_feat = opt_feat.view(bs, -1, self.feat_sz_s, self.feat_sz_s)  # (B, C, 16, 16)

        if self.head_type == "CORNER":
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, 1, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   'gate_weights': gate_weights,
                   }
            return out
        elif self.head_type == "CENTER":
            score_map_ctr, bbox, size_map, offset_map, max_score = self.box_head(opt_feat, gt_score_map)
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, 1, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map_ctr,
                   'size_map': size_map,
                   'offset_map': offset_map,
                   'gate_weights': gate_weights,
                   }
            return out
        else:
            raise NotImplementedError


def build_gaftrack(cfg, training=True):
    """
    Build the GAFTrack model from an EasyDict config.

    Constructs the dual-stream ViT-B/16 backbone, attaches GAFM and the
    CENTER detection head. When training=True, loads OSTrack pretrained
    weights (strict=False so GAFM parameters are randomly initialised).
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pretrained_path = os.path.join(current_dir, '../../../pretrained_models')
    if cfg.MODEL.PRETRAIN_FILE and ('GAFTrack' not in cfg.MODEL.PRETRAIN_FILE) and training:
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
        print('Load pretrained model from: ' + pretrained)
    else:
        pretrained = ''

    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_gaf':
        backbone = vit_base_patch16_224_gaf(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                            fusion_loc=cfg.MODEL.BACKBONE.FUSION_LOC,
                                            gaf_drop_path=cfg.TRAIN.GAF_DROP_PATH
                                            )
    else:
        raise NotImplementedError

    hidden_dim = backbone.embed_dim
    patch_start_index = 1

    backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)

    box_head = build_box_head(cfg, hidden_dim)

    model = GAFTrack(
        backbone,
        box_head,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
        gafm_cfg=cfg.MODEL.GAFM,
    )

    # Load from OSTrack pretrained weights (strict=False to skip GAFM params)
    if 'OSTrack' in cfg.MODEL.PRETRAIN_FILE and training:
        pretrained_file = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
        checkpoint = torch.load(pretrained_file, map_location="cpu")
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
        print('Load pretrained model from: ' + cfg.MODEL.PRETRAIN_FILE)

    return model
