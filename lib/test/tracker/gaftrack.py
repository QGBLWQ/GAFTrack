import math

from lib.models.gaftrack import build_gaftrack
from lib.test.tracker.basetracker import BaseTracker
import torch
import numpy as np

from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.test.utils.tracker_utils import vis_attn_maps
from lib.train.data.processing_utils import sample_target
from scipy.ndimage import gaussian_filter
# for debug
import cv2
import os

from lib.test.tracker.data_utils import Preprocessor
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond


class GAFTrack(BaseTracker):
    def __init__(self, params, dataset_name):
        super(GAFTrack, self).__init__(params)
        network = build_gaftrack(params.cfg, training=False)
        ckpt = torch.load(self.params.checkpoint, map_location='cpu')
        state_dict = ckpt.get('net', ckpt)
        missing, unexpected = network.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[GAFTrack] Missing keys ({len(missing)}): {missing[:5]} ...")
        if unexpected:
            print(f"[GAFTrack] Unexpected keys ({len(unexpected)}): {unexpected[:5]} ...")
        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()
        self.preprocessor = Preprocessor()
        self.state = None

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        # motion constrain
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        # for debug
        self.debug = params.debug
        self.use_visdom = False  # Visdom disabled; debug frames saved to disk
        self.debug_interval = getattr(params, 'debug_interval', 1)  # save every N frames
        self.frame_id = 0
        self.seq_name = 'seq'
        # derive a label from the parameter_name (preferred) or checkpoint path
        self._param_tag = getattr(params, 'parameter_name', None)
        if not self._param_tag:
            ckpt_str = str(getattr(params, 'checkpoint', 'unknown'))
            self._param_tag = os.path.splitext(os.path.basename(ckpt_str))[0]
        # gate weight log for per-sequence time-series curve (debug mode only)
        self.gate_log = []   # list of (frame_id, w_rgb, w_tir)
        if self.debug:
            if not self.use_visdom:
                pass  # save_dir set per-sequence in initialize()
            else:
                # self.add_hook()
                self._init_visdom(None, 1)
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes
        self.z_dict1 = {}

    def _apply_rgb_only_override(self, nested):
        if getattr(self.cfg.MODEL.BACKBONE, 'RGB_ONLY', False):
            nested.tensors[:, 3:, :, :] = nested.tensors[:, :3, :, :].clone()
        return nested

    def initialize(self, image, info: dict):
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr = sample_target(image[0], info['init_bbox'], self.params.template_factor,
                                                    output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr, z_amask_arr)
        template = self._apply_rgb_only_override(template)
        with torch.no_grad():
            self.z_dict1 = template

        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(info['init_bbox'], resize_factor,
                                                        template.tensors.device).squeeze(1)
            self.box_mask_z = generate_mask_cond(self.cfg, 1, template.tensors.device, template_bbox)

        # save states
        self.state = [info['init_bbox'], info['init_bbox']]
        self.frame_id = 0
        self.gate_log = []   # reset per sequence
        # set per-sequence debug output directory
        self.seq_name = info.get('seq_name', info.get('sequence_name', 'seq'))
        if self.debug and not self.use_visdom:
            self.save_dir = os.path.join('debug', self._param_tag, self.seq_name)
            os.makedirs(self.save_dir, exist_ok=True)
            # Write init bbox (frame 0) to sidecar pred_boxes.txt
            x, y, w, h = info['init_bbox']
            with open(os.path.join(self.save_dir, 'pred_boxes.txt'), 'w') as _f:
                _f.write(f"0\t{int(x)}\t{int(y)}\t{int(w)}\t{int(h)}\n")
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def update_template(self, image, bbox):
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr = sample_target(image[1], bbox, self.params.template_factor,
                                                    output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr, z_amask_arr)
        template = self._apply_rgb_only_override(template)
        with torch.no_grad():
            self.z_dict1 = template

        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(bbox, resize_factor,
                                                        template.tensors.device).squeeze(1)
            self.box_mask_z = generate_mask_cond(self.cfg, 1, template.tensors.device, template_bbox)

    def track(self, image, info: dict = None):
        H, W, _ = image[0].shape
        self.frame_id += 1
        x_patch_arr, resize_factor, x_amask_arr = sample_target(image[1], self.state[1], self.params.search_factor,
                                                                output_sz=self.params.search_size)  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr, x_amask_arr)
        search = self._apply_rgb_only_override(search)
        with torch.no_grad():
            x_dict = search
            out_dict = self.network.forward(
                template=[self.z_dict1.tensors[:,:3,:,:],self.z_dict1.tensors[:,3:,:,:]],
                search=[x_dict.tensors[:,:3,:,:], x_dict.tensors[:,3:,:,:]], ce_template_mask=self.box_mask_z)

        # add hann windows
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'])
        max_score = best_score[0][0].item()
        pred_boxes = pred_boxes.view(-1, 4)
        # Baseline: Take the mean of all pred boxes as the final result
        pred_box = (pred_boxes.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state[0] = self.state[1]
        self.state[1] = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        # Extract gate weights before debug so they can appear in the overlay
        gate_weights = None
        if 'gate_weights' in out_dict:
            gate_weights = out_dict['gate_weights'].squeeze(0).cpu().tolist()  # [w_rgb, w_tir]
        if self.debug and gate_weights is not None:
            self.gate_log.append((self.frame_id, gate_weights[0], gate_weights[1]))

        # Save current bbox to sidecar file (guarantees IoU calc matches debug frames)
        if self.debug and hasattr(self, 'save_dir'):
            x, y, w, h = self.state[1]
            with open(os.path.join(self.save_dir, 'pred_boxes.txt'), 'a') as _f:
                _f.write(f"{self.frame_id}\t{int(x)}\t{int(y)}\t{int(w)}\t{int(h)}\n")

        # for debug
        if self.debug:
            if not self.use_visdom:
                # image[1] is the current concatenated frame (H, W, 6): first 3ch RGB, last 3ch TIR
                self._save_debug_frame(image[1], self.state[1], gate_weights, info)
            else:
                if self.frame_id % 5 == 0:
                    vis_attn_maps(pred_score_map.cpu(), x1=self.z_patch_arr[:, :, :3], x2=x_patch_arr[:, :, :3], x3=x_patch_arr[:, :, 3:],
                                  x1_title='TemplateV', x2_title='SearchV', x3_title='SearchI',
                                  save_path='vis_attn_weights/t2sv_vis/%04d_v' % self.frame_id)

                while self.pause_mode:
                    if self.step:
                        self.step = False
                        break

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save}
        else:
            return {"target_bbox": self.state[1],
                    "best_score": max_score,
                    "gate_weights": gate_weights}

    def _draw_gate_overlay(self, frame_bgr, w_rgb, w_tir):
        """Draw RGB/TIR gate weight bars in the top-left corner of frame_bgr (in-place)."""
        H, W = frame_bgr.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        fscale, thick = 0.38, 1

        # Panel region: top-left 170×72 px
        px0, py0 = 5, 5
        panel_w, panel_h = 165, 72
        # Clamp to frame bounds
        px1 = min(px0 + panel_w, W)
        py1 = min(py0 + panel_h, H)

        # Semi-transparent dark background
        roi = frame_bgr[py0:py1, px0:px1].astype(np.float32)
        frame_bgr[py0:py1, px0:px1] = (roi * 0.30).clip(0, 255).astype(np.uint8)

        label_x = px0 + 2
        bar_x   = px0 + 36          # bar starts after "RGB"/"TIR" label
        bar_max = panel_w - 44       # max bar width in pixels
        bar_h   = 10                 # bar height in pixels
        WHITE   = (255, 255, 255)

        # --- Frame ID ---
        cv2.putText(frame_bgr, f"Frame {self.frame_id:04d}",
                    (label_x, py0 + 13), font, fscale, WHITE, thick)

        # --- RGB bar (steel-blue in BGR: 180, 120, 50) ---
        cy = py0 + 30
        cv2.putText(frame_bgr, "RGB", (label_x, cy + 3), font, fscale, (210, 160, 80), thick)
        # grey track
        cv2.rectangle(frame_bgr, (bar_x, cy - bar_h + 2), (bar_x + bar_max, cy + 2), (70, 70, 70), -1)
        # filled portion
        cv2.rectangle(frame_bgr, (bar_x, cy - bar_h + 2),
                      (bar_x + int(bar_max * w_rgb), cy + 2), (200, 110, 40), -1)
        cv2.putText(frame_bgr, f"{w_rgb:.2f}",
                    (bar_x + bar_max + 3, cy + 3), font, fscale, WHITE, thick)

        # --- TIR bar (orange in BGR: 40, 140, 240) ---
        cy = py0 + 52
        cv2.putText(frame_bgr, "TIR", (label_x, cy + 3), font, fscale, (60, 170, 255), thick)
        cv2.rectangle(frame_bgr, (bar_x, cy - bar_h + 2), (bar_x + bar_max, cy + 2), (70, 70, 70), -1)
        cv2.rectangle(frame_bgr, (bar_x, cy - bar_h + 2),
                      (bar_x + int(bar_max * w_tir), cy + 2), (30, 130, 240), -1)
        cv2.putText(frame_bgr, f"{w_tir:.2f}",
                    (bar_x + bar_max + 3, cy + 3), font, fscale, WHITE, thick)

    def _save_debug_frame(self, concat_frame, bbox, gate_weights, info=None):
        """Save side-by-side RGB | TIR frame with predicted bbox, GT bbox, and gate weight overlay.

        Args:
            concat_frame: (H, W, 6) numpy array, first 3 channels RGB, last 3 channels TIR, in RGB colour order.
            bbox:         [x1, y1, w, h] predicted bounding box in full-frame coordinates.
            gate_weights: [w_rgb, w_tir] or None.
            info:         frame info dict (may contain 'gt_bbox').
        """
        # ---- RGB frame ----
        rgb_frame = concat_frame[:, :, :3]
        frame_bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        # ---- TIR frame (convert single-channel thermal stored as 3-ch to grey-heat) ----
        tir_frame = concat_frame[:, :, 3:]
        tir_bgr = cv2.cvtColor(tir_frame, cv2.COLOR_RGB2BGR)

        # ---- Predicted bbox — green (both panels) ----
        x1, y1, w, h = [int(v) for v in bbox]
        cv2.rectangle(frame_bgr, (x1, y1), (x1 + w, y1 + h), (0, 220, 0), 2)
        cv2.rectangle(tir_bgr,   (x1, y1), (x1 + w, y1 + h), (0, 220, 0), 2)

        # ---- GT bbox — red (both panels) ----
        if info is not None and 'gt_bbox' in info:
            gt = info['gt_bbox']
            if gt is not None and len(gt) == 4:
                gx1, gy1, gw, gh = [int(v) for v in gt]
                cv2.rectangle(frame_bgr, (gx1, gy1), (gx1 + gw, gy1 + gh), (0, 0, 220), 2)
                cv2.rectangle(tir_bgr,   (gx1, gy1), (gx1 + gw, gy1 + gh), (0, 0, 220), 2)

        # ---- Gate weight overlay on RGB panel only ----
        if gate_weights is not None:
            self._draw_gate_overlay(frame_bgr, gate_weights[0], gate_weights[1])

        # ---- Label panels ----
        font, fscale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        cv2.putText(frame_bgr, "RGB", (6, frame_bgr.shape[0] - 6), font, fscale, (200, 200, 200), thick)
        cv2.putText(tir_bgr,   "TIR", (6, tir_bgr.shape[0]   - 6), font, fscale, (200, 200, 200), thick)

        # ---- White divider + side-by-side concat ----
        divider = np.full((frame_bgr.shape[0], 3, 3), 200, dtype=np.uint8)
        combined = np.concatenate([frame_bgr, divider, tir_bgr], axis=1)

        # Only save every debug_interval frames to keep disk I/O manageable
        if self.frame_id % self.debug_interval == 0:
            save_path = os.path.join(self.save_dir, f"{self.frame_id:04d}.jpg")
            cv2.imwrite(save_path, combined)

    def save_gate_curve(self):
        """Save a gate-weight time-series plot for the current sequence (debug mode only).
        Output: {save_dir}/gate_curve.png
        Call this after a sequence finishes tracking.
        """
        if not self.gate_log:
            return
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            frames  = [t[0] for t in self.gate_log]
            rgb_ws  = [t[1] for t in self.gate_log]
            tir_ws  = [t[2] for t in self.gate_log]

            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(frames, rgb_ws, color='#C86428', linewidth=1.2, label='RGB weight')
            ax.plot(frames, tir_ws, color='#1E88E5', linewidth=1.2, label='TIR weight')
            ax.axhline(0.5, color='gray', linewidth=0.8, linestyle='--', alpha=0.6)
            ax.set_ylim(0.0, 1.0)
            ax.set_xlabel('Frame')
            ax.set_ylabel('Gate weight')
            ax.set_title(f'Gate weights — {self.seq_name}')
            ax.legend(loc='upper right', fontsize=8)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()

            curve_path = os.path.join(self.save_dir, 'gate_curve.png')
            fig.savefig(curve_path, dpi=120)
            plt.close(fig)
            print(f'  [debug] gate curve saved: {curve_path}')
        except Exception as e:
            print(f'  [debug] gate curve save failed: {e}')

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[1][0] + 0.5 * self.state[1][2], self.state[1][1] + 0.5 * self.state[1][3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1) # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def add_hook(self):
        conv_features, enc_attn_weights, dec_attn_weights = [], [], []

        for i in range(12):
            self.network.backbone.blocks[i].attn.register_forward_hook(
                # lambda self, input, output: enc_attn_weights.append(output[1])
                lambda self, input, output: enc_attn_weights.append(output[1])
            )

        self.enc_attn_weights = enc_attn_weights


def get_tracker_class():
    return GAFTrack
