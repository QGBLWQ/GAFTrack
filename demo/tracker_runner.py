from __future__ import annotations

import os, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Any, List

import cv2
import numpy as np

from lib.test.tracker.gaftrack import get_tracker_class


def _load_one_frame(v_path, i_path):
    v_img = cv2.imread(str(v_path), cv2.IMREAD_COLOR)
    i_img = cv2.imread(str(i_path), cv2.IMREAD_COLOR)
    if v_img is None or i_img is None:
        raise FileNotFoundError(str(v_path))
    v_rgb = cv2.cvtColor(v_img, cv2.COLOR_BGR2RGB)
    i_rgb = cv2.cvtColor(i_img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(np.concatenate([v_rgb, i_rgb], axis=2))


class TrackerRunner:
    def __init__(self, params, dataset_name='demo'):
        tracker_class = get_tracker_class()
        self.tracker = tracker_class(params, dataset_name)
        self.params = params
        self.sequence = None
        self._frames = None
        self._results = None
        self._track_lock = threading.Lock()

    def initialize(self, sequence, init_bbox):
        self.sequence = sequence
        self._preload_frames()
        n = sequence.frame_count
        self._results = [None] * n
        frame = self._build_frame(0, 0)
        info = {'init_bbox': init_bbox, 'seq_name': sequence.seq_name}
        out = self.tracker.initialize(frame, info) or {}
        t = threading.Thread(target=self._bg_precompute, daemon=True)
        t.start()
        return {
            'ok': True,
            'frame_count': n,
            'init_bbox': init_bbox,
            'all_boxes': out.get('all_boxes'),
        }

    def track(self, frame_idx):
        while self._results[frame_idx] is None:
            time.sleep(0.0005)
        return self._results[frame_idx]

    def _bg_precompute(self):
        n = self.sequence.frame_count
        for i in range(1, n):
            frame = self._build_frame(i - 1, i)
            with self._track_lock:
                out = self.tracker.track(frame, info={})
            self._results[i] = {
                'bbox': [float(v) for v in out['target_bbox']],
                'best_score': float(out.get('best_score', 0.0)),
                'gate_weights': out.get('gate_weights'),
            }

    def _preload_frames(self):
        seq = self.sequence
        t0 = time.perf_counter()
        pairs = list(zip(seq.visible_frames, seq.infrared_frames))
        with ThreadPoolExecutor(max_workers=4) as pool:
            frames = list(pool.map(lambda p: _load_one_frame(p[0], p[1]), pairs))
        self._frames = frames
        elapsed = (time.perf_counter() - t0) * 1000
        mem_mb = sum(arr.nbytes for arr in frames) / 1024 / 1024
        print('[preload] %s: %d frames, %.0fMB in %.0fms' % (seq.seq_name, len(frames), mem_mb, elapsed))

    def _build_frame(self, prev_idx, curr_idx):
        if self._frames is not None:
            return [self._frames[prev_idx], self._frames[curr_idx]]
        prev_v = self._read_rgb(self.sequence.visible_frames[prev_idx])
        prev_i = self._read_rgb(self.sequence.infrared_frames[prev_idx])
        curr_v = self._read_rgb(self.sequence.visible_frames[curr_idx])
        curr_i = self._read_rgb(self.sequence.infrared_frames[curr_idx])
        return [np.concatenate([prev_v, prev_i], axis=2), np.concatenate([curr_v, curr_i], axis=2)]

    def _read_rgb(self, path):
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(str(path))
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
