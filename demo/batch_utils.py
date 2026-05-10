from __future__ import annotations

from typing import Any, Dict, List


def collect_batch_results(state, start_frame: int, batch_size: int) -> List[Dict[str, Any]]:
    if not state.initialized:
        raise RuntimeError("Session not initialized")
    if start_frame != state.current_frame + 1:
        raise RuntimeError(f"Expected next frame {state.current_frame + 1}, got {start_frame}")

    results: List[Dict[str, Any]] = []
    current_frame = start_frame
    for _ in range(batch_size):
        if current_frame >= state.frame_count:
            break
        result = state.runner.track(current_frame)
        state.current_frame = current_frame
        item = {"frame_idx": current_frame}
        item.update(result)
        results.append(item)
        current_frame += 1
    return results
