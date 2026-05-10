from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")


@dataclass
class SequencePaths:
    seq_name: str
    visible_frames: List[str]
    infrared_frames: List[str]
    ground_truth_boxes: List[List[float]] | None = None
    ground_truth_source: str | None = None
    initial_bbox: List[float] | None = None
    initial_bbox_source: str | None = None
    initial_bbox_error: str | None = None

    @property
    def frame_count(self) -> int:
        return min(len(self.visible_frames), len(self.infrared_frames))


class SequenceResolver:
    def __init__(self, dataset_root: str):
        self.dataset_root = Path(dataset_root)

    def resolve(self, seq_name: str) -> SequencePaths:
        seq_dir = self._locate_sequence_dir(seq_name)
        if seq_dir is None:
            raise FileNotFoundError(f"Sequence not found under {self.dataset_root}: {seq_name}")

        visible_dir, infrared_dir = self._find_modal_dirs(seq_dir)
        visible_frames = self._list_frames(visible_dir)
        infrared_frames = self._list_frames(infrared_dir)
        if not visible_frames or not infrared_frames:
            raise FileNotFoundError(f"Missing visible/infrared frames under: {seq_dir}")
        if len(visible_frames) != len(infrared_frames):
            raise RuntimeError(
                f"Frame count mismatch for {seq_name}: visible={len(visible_frames)} infrared={len(infrared_frames)}"
            )
        initial_bbox, initial_bbox_source, initial_bbox_error = self._load_initial_bbox(seq_dir)
        ground_truth_boxes, ground_truth_source = self._load_ground_truth(seq_dir)
        return SequencePaths(
            seq_name=seq_name,
            visible_frames=visible_frames,
            infrared_frames=infrared_frames,
            initial_bbox=initial_bbox,
            initial_bbox_source=initial_bbox_source,
            initial_bbox_error=initial_bbox_error,
            ground_truth_boxes=ground_truth_boxes,
            ground_truth_source=ground_truth_source,
        )

    def list_sequences(self) -> List[str]:
        if not self.dataset_root.exists():
            return []
        direct = [item.name for item in self.dataset_root.iterdir() if item.is_dir() and self._contains_modal_dirs(item)]
        if direct:
            return sorted(direct)
        nested: List[str] = []
        for parent in self.dataset_root.iterdir():
            if not parent.is_dir():
                continue
            for child in parent.iterdir():
                if child.is_dir() and self._contains_modal_dirs(child):
                    nested.append(child.name)
        return sorted(nested)

    def _locate_sequence_dir(self, seq_name: str) -> Path | None:
        direct = self.dataset_root / seq_name
        if direct.exists():
            return direct
        for parent in self.dataset_root.iterdir():
            if not parent.is_dir():
                continue
            candidate = parent / seq_name
            if candidate.exists():
                return candidate
        return None

    def _contains_modal_dirs(self, seq_dir: Path) -> bool:
        try:
            self._find_modal_dirs(seq_dir)
            return True
        except FileNotFoundError:
            return False

    def _find_modal_dirs(self, seq_dir: Path) -> Tuple[Path, Path]:
        candidates = [
            (seq_dir / "visible", seq_dir / "infrared"),
            (seq_dir / "vis", seq_dir / "inf"),
            (seq_dir / "rgb", seq_dir / "tir"),
            (seq_dir / "v", seq_dir / "i"),
        ]
        for visible_dir, infrared_dir in candidates:
            if visible_dir.exists() and infrared_dir.exists():
                return visible_dir, infrared_dir
        raise FileNotFoundError(f"Could not locate visible/infrared subdirectories in: {seq_dir}")

    def _list_frames(self, frame_dir: Path) -> List[str]:
        frames: List[Path] = []
        for pattern in IMAGE_EXTS:
            frames.extend(frame_dir.glob(pattern))
        return [str(path) for path in sorted(frames)]

    def _load_initial_bbox(self, seq_dir: Path) -> Tuple[List[float] | None, str | None, str | None]:
        init_path = seq_dir / "init.txt"
        if not init_path.exists():
            return None, None, None
        try:
            rows = self._parse_bbox_rows(init_path, max_rows=1, error_label="initial bbox")
        except RuntimeError as exc:
            return None, str(init_path), str(exc)
        if not rows:
            return None, str(init_path), f"Missing initial bbox row in {init_path}"
        return rows[0], str(init_path), None

    def _load_ground_truth(self, seq_dir: Path) -> Tuple[List[List[float]] | None, str | None]:
        candidates = ("visible.txt", "init.txt", "infrared.txt")
        for filename in candidates:
            gt_path = seq_dir / filename
            if not gt_path.exists():
                continue
            try:
                rows = self._parse_bbox_rows(gt_path, error_label="ground-truth")
            except RuntimeError:
                if filename == "init.txt":
                    continue
                raise
            if not rows:
                if filename == "init.txt":
                    continue
                return None, str(gt_path)
            return rows, str(gt_path)
        return None, None

    def _parse_bbox_rows(
        self,
        gt_path: Path,
        max_rows: int | None = None,
        error_label: str = "bbox",
    ) -> List[List[float]]:
        rows: List[List[float]] = []
        for line_no, raw_line in enumerate(gt_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 4:
                raise RuntimeError(f"Malformed {error_label} row in {gt_path} at line {line_no}: {raw_line!r}")
            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
            except ValueError:
                raise RuntimeError(f"Malformed {error_label} row in {gt_path} at line {line_no}: {raw_line!r}")
            if max_rows is not None and len(rows) >= max_rows:
                break
        return rows
