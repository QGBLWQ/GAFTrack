from __future__ import annotations

import math
from enum import Enum
from typing import Sequence


class TimelineMarker(str, Enum):
    NEUTRAL = "neutral"
    FULL_ADVANTAGE = "full_advantage"
    BASELINE_ADVANTAGE = "baseline_advantage"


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
