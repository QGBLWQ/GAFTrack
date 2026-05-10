from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any, List

import cv2
import numpy as np

from lib.test.tracker.gaftrack import get_tracker_class


class TrackerRunner:
    def __init__(self, params, dataset_name: str = "demo"):
        tracker_class = get_tracker_class()
        self.tracker = tracker_class(params, dataset_name)
        self.params = params
        self.sequence = None

    def initialize(self, sequence, init_bbox: List[float]) -> Dict[str, Any]:
        self.sequence = sequence
        frame = self._build_frame(0, 0)
        info = {"init_bbox": init_bbox, "seq_name": sequence.seq_name}
        out = self.tracker.initialize(frame, info) or {}
        return {
            "ok": True,
            "frame_count": sequence.frame_count,
            "init_bbox": init_bbox,
            "all_boxes": out.get("all_boxes"),
        }

    def track(self, frame_idx: int) -> Dict[str, Any]:
        if self.sequence is None:
            raise RuntimeError("Tracker session has not been initialized")
        if frame_idx <= 0:
            raise ValueError("frame_idx must be >= 1 for track()")
        if frame_idx >= self.sequence.frame_count:
            raise IndexError(f"frame_idx {frame_idx} out of range for sequence length {self.sequence.frame_count}")
        frame = self._build_frame(frame_idx - 1, frame_idx)
        out = self.tracker.track(frame, info={})
        return {
            "bbox": [float(v) for v in out["target_bbox"]],
            "best_score": float(out.get("best_score", 0.0)),
            "gate_weights": out.get("gate_weights"),
        }

    def _build_frame(self, prev_idx: int, curr_idx: int):
        prev_v = self._read_rgb(self.sequence.visible_frames[prev_idx])
        prev_i = self._read_rgb(self.sequence.infrared_frames[prev_idx])
        curr_v = self._read_rgb(self.sequence.visible_frames[curr_idx])
        curr_i = self._read_rgb(self.sequence.infrared_frames[curr_idx])
        return [
            np.concatenate([prev_v, prev_i], axis=2),
            np.concatenate([curr_v, curr_i], axis=2),
        ]

    def _read_rgb(self, path: str):
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
