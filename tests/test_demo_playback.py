from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.playback_cache import TimelineMarker, classify_difference_marker, compute_iou_xywh
from demo.sequence_loader import SequenceResolver


def test_sequence_resolver_prefers_visible_gt_before_init_and_infrared(tmp_path):
    seq_dir = tmp_path / "seq1"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")

    (seq_dir / "visible.txt").write_text("1,2,3,4\n", encoding="utf-8")
    (seq_dir / "init.txt").write_text("9,9,9,9\n", encoding="utf-8")
    (seq_dir / "infrared.txt").write_text("8,8,8,8\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq1")

    assert resolved.ground_truth_source == str(seq_dir / "visible.txt")
    assert resolved.ground_truth_boxes == [[1.0, 2.0, 3.0, 4.0]]


def test_sequence_resolver_uses_init_gt_when_visible_missing(tmp_path):
    seq_dir = tmp_path / "seq2"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")

    (seq_dir / "init.txt").write_text("5 6 7 8\n", encoding="utf-8")
    (seq_dir / "infrared.txt").write_text("8,8,8,8\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq2")

    assert resolved.ground_truth_source == str(seq_dir / "init.txt")
    assert resolved.ground_truth_boxes == [[5.0, 6.0, 7.0, 8.0]]


def test_sequence_resolver_uses_infrared_gt_when_higher_priority_missing(tmp_path):
    seq_dir = tmp_path / "seq3"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")

    (seq_dir / "infrared.txt").write_text("9,10,11,12\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq3")

    assert resolved.ground_truth_source == str(seq_dir / "infrared.txt")
    assert resolved.ground_truth_boxes == [[9.0, 10.0, 11.0, 12.0]]


def test_classify_difference_marker_uses_signed_threshold():
    assert classify_difference_marker(0.2, threshold=0.1) == TimelineMarker.FULL_ADVANTAGE
    assert classify_difference_marker(-0.2, threshold=0.1) == TimelineMarker.BASELINE_ADVANTAGE
    assert classify_difference_marker(0.05, threshold=0.1) == TimelineMarker.NEUTRAL
    assert classify_difference_marker(None, threshold=0.1) == TimelineMarker.NEUTRAL


def test_classify_difference_marker_marks_exact_threshold_boundaries():
    assert classify_difference_marker(0.1, threshold=0.1) == TimelineMarker.FULL_ADVANTAGE
    assert classify_difference_marker(-0.1, threshold=0.1) == TimelineMarker.BASELINE_ADVANTAGE


def test_compute_iou_xywh_returns_overlap_ratio():
    iou = compute_iou_xywh([0, 0, 10, 10], [5, 5, 10, 10])
    assert round(iou, 3) == 0.143


def test_compute_iou_xywh_returns_zero_for_none_or_malformed_boxes():
    assert compute_iou_xywh(None, [0, 0, 10, 10]) == 0.0
    assert compute_iou_xywh([0, 0], [0, 0, 10, 10]) == 0.0
    assert compute_iou_xywh([0, 0, float("nan"), 10], [0, 0, 10, 10]) == 0.0
    assert compute_iou_xywh([0, 0, 10, 10], [0, 0, float("inf"), 10]) == 0.0


def test_sequence_resolver_raises_for_malformed_gt_rows(tmp_path):
    seq_dir = tmp_path / "seq_bad_gt"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")
    (seq_dir / "visible.txt").write_text("1,2,3\n", encoding="utf-8")

    try:
        SequenceResolver(str(tmp_path)).resolve("seq_bad_gt")
        raise AssertionError("Expected RuntimeError for malformed GT row")
    except RuntimeError as exc:
        assert "Malformed ground-truth row" in str(exc)


def test_sequence_resolver_raises_for_nonnumeric_gt_rows(tmp_path):
    seq_dir = tmp_path / "seq_bad_gt_nonnum"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")
    (seq_dir / "visible.txt").write_text("1,2,three,4\n", encoding="utf-8")

    try:
        SequenceResolver(str(tmp_path)).resolve("seq_bad_gt_nonnum")
        raise AssertionError("Expected RuntimeError for non-numeric GT row")
    except RuntimeError as exc:
        assert "Malformed ground-truth row" in str(exc)


def test_sequence_resolver_allows_gt_frame_count_mismatch(tmp_path):
    seq_dir = tmp_path / "seq_mismatch_gt"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v1")
    (visible_dir / "0002.jpg").write_bytes(b"v2")
    (infrared_dir / "0001.jpg").write_bytes(b"i1")
    (infrared_dir / "0002.jpg").write_bytes(b"i2")
    (seq_dir / "visible.txt").write_text("1,2,3,4\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq_mismatch_gt")

    assert resolved.frame_count == 2
    assert resolved.ground_truth_boxes == [[1.0, 2.0, 3.0, 4.0]]
    assert resolved.ground_truth_source == str(seq_dir / "visible.txt")
