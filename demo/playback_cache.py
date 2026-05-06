from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

import cv2
import numpy as np


class TimelineMarker(str, Enum):
    NEUTRAL = "neutral"
    FULL_ADVANTAGE = "full_advantage"
    BASELINE_ADVANTAGE = "baseline_advantage"


@dataclass
class CachedFrameEntry:
    frame_idx: int
    full_frame_bytes: bytes
    baseline_frame_bytes: bytes | None
    full_info: Any
    baseline_info: Any | None
    marker: TimelineMarker
    iou_full: float | None = None
    iou_baseline: float | None = None
    delta_iou: float | None = None


def classify_difference_marker(delta_iou: float | None, threshold: float) -> TimelineMarker:
    if delta_iou is None:
        return TimelineMarker.NEUTRAL
    if delta_iou >= threshold:
        return TimelineMarker.FULL_ADVANTAGE
    if delta_iou <= -threshold:
        return TimelineMarker.BASELINE_ADVANTAGE
    return TimelineMarker.NEUTRAL


def compute_iou_xywh(box_a: Sequence[float] | None, box_b: Sequence[float] | None) -> float:
    try:
        if box_a is None or box_b is None or len(box_a) < 4 or len(box_b) < 4:
            return 0.0
        ax1, ay1, aw, ah = map(float, box_a[:4])
        bx1, by1, bw, bh = map(float, box_b[:4])
    except (TypeError, ValueError):
        return 0.0
    if not all(math.isfinite(v) for v in (ax1, ay1, aw, ah, bx1, by1, bw, bh)):
        return 0.0

    ax2 = ax1 + max(0.0, aw)
    ay2 = ay1 + max(0.0, ah)
    bx2 = bx1 + max(0.0, bw)
    by2 = by1 + max(0.0, bh)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, aw) * max(0.0, ah)
    area_b = max(0.0, bw) * max(0.0, bh)
    union_area = area_a + area_b - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


class PlaybackCache:
    def __init__(self, jpeg_quality: int = 90):
        self._jpeg_quality = int(jpeg_quality)
        self._entries: dict[int, CachedFrameEntry] = {}

    def clear(self) -> None:
        self._entries.clear()

    def store_frame(
        self,
        frame_idx: int,
        full_frame: np.ndarray,
        baseline_frame: np.ndarray | None,
        full_info: Any,
        baseline_info: Any | None,
        marker: TimelineMarker,
        iou_full: float | None = None,
        iou_baseline: float | None = None,
        delta_iou: float | None = None,
    ) -> None:
        self._entries[frame_idx] = CachedFrameEntry(
            frame_idx=frame_idx,
            full_frame_bytes=self._encode_frame(full_frame),
            baseline_frame_bytes=self._encode_frame(baseline_frame) if baseline_frame is not None else None,
            full_info=copy.deepcopy(full_info),
            baseline_info=copy.deepcopy(baseline_info),
            marker=marker,
            iou_full=iou_full,
            iou_baseline=iou_baseline,
            delta_iou=delta_iou,
        )

    def get_entry(self, frame_idx: int) -> CachedFrameEntry:
        return self._entries[frame_idx]

    def get_frame_image(self, frame_idx: int, model_key: str) -> np.ndarray | None:
        if frame_idx not in self._entries:
            return None
        entry = self.get_entry(frame_idx)
        if model_key == "full_gafm":
            return self._decode_frame(entry.full_frame_bytes)
        if model_key == "baseline":
            if entry.baseline_frame_bytes is None:
                return None
            return self._decode_frame(entry.baseline_frame_bytes)
        return None

    def cached_range(self) -> tuple[int, int] | None:
        if not self._entries:
            return None
        frame_indices = sorted(self._entries)
        return frame_indices[0], frame_indices[-1]

    def max_cached_frame(self) -> int | None:
        if not self._entries:
            return None
        return max(self._entries)

    def nearest_cached_frame(self, frame_idx: int) -> int | None:
        if not self._entries:
            return None
        frame_indices = sorted(self._entries)
        if frame_idx <= frame_indices[0]:
            return frame_indices[0]
        if frame_idx >= frame_indices[-1]:
            return frame_indices[-1]
        return min(frame_indices, key=lambda idx: (abs(idx - frame_idx), idx))

    def marker_map(self) -> dict[int, TimelineMarker]:
        return {frame_idx: self._entries[frame_idx].marker for frame_idx in sorted(self._entries)}

    def _encode_frame(self, frame: np.ndarray) -> bytes:
        bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(
            ".jpg",
            bgr_frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
        )
        if not ok:
            raise RuntimeError("Failed to encode cached frame")
        return encoded.tobytes()

    def _decode_frame(self, frame_bytes: bytes) -> np.ndarray:
        encoded = np.frombuffer(frame_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("Failed to decode cached frame")
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
