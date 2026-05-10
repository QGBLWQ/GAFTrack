import json
import sys
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.remote_client import RemoteClient
from demo.runtime_log import DemoRuntimeLogger
from demo.demo_app import build_compare_runtime_state, build_startup_status_text


class DummySignal:
    def __init__(self):
        self.calls = []

    def emit(self, *args):
        self.calls.append(args)


def test_remote_client_error_message_uses_current_tunnel_target():
    client = RemoteClient("http://127.0.0.1:8010")

    with patch("urllib.request.urlopen", side_effect=URLError("boom")):
        try:
            client.health()
        except RuntimeError as exc:
            message = str(exc)
        else:
            raise AssertionError("Expected RuntimeError")

    assert "ssh -N -L 8010:127.0.0.1:8010" in message


def test_remote_client_tunnel_command_uses_config_when_provided():
    tunnel_cfg = {"host": "myhost.local", "port": 2222, "user": "me", "remote_port": 9090}
    client = RemoteClient("http://127.0.0.1:8010", tunnel_cfg)
    cmd = client.tunnel_command
    assert "myhost.local" in cmd
    assert "2222" in cmd
    assert "me@" in cmd
    assert "9090" in cmd


def test_runtime_logger_writes_jsonl_event(tmp_path):
    log_path = tmp_path / "demo_runtime.log"
    logger = DemoRuntimeLogger(log_path)

    logger.log("track_failed", frame_idx=7, model_key="baseline", error="boom")

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "track_failed"
    assert payload["frame_idx"] == 7
    assert payload["model_key"] == "baseline"
    assert payload["error"] == "boom"
    assert "timestamp" in payload


def test_compare_runtime_state_preserves_baseline_failure_visibility():
    state = build_compare_runtime_state(compare_requested=True, baseline_failed=True)

    assert state["show_baseline_panel"] is True
    assert state["mode_label"] == "对比模式"
    assert state["baseline_status"] == "初始化失败"


def test_client_config_includes_buffered_playback_defaults():
    from demo.config_loader import load_client_config

    config = load_client_config(str(PROJECT_ROOT / "demo" / "config" / "client.yaml"))
    client = config["client"]
    assert client["display_fps"] == 6
    assert client["initial_buffer_seconds"] == 0.8
    assert client["batch_size"] == 12
    assert client["buffer_low_watermark"] == 8
    assert client["buffer_high_watermark"] == 24


def test_compute_initial_buffer_target_frames_uses_display_fps():
    from demo.demo_app import compute_initial_buffer_target_frames

    assert compute_initial_buffer_target_frames(display_fps=25, initial_buffer_seconds=0.8) == 20




def test_remote_client_track_batch_posts_batch_payload():
    client = RemoteClient("http://127.0.0.1:8010", None)
    captured = {}

    def fake_post(self, path, payload):
        captured["path"] = path
        captured["payload"] = payload
        return {"ok": True, "results": []}

    with patch.object(RemoteClient, "_post", fake_post):
        response = client.track_batch("session-1", start_frame=5, batch_size=12)

    assert captured["path"] == "/session/track_batch"
    assert captured["payload"] == {"session_id": "session-1", "start_frame": 5, "batch_size": 12}
    assert response == {"ok": True, "results": []}




def test_batch_fetch_worker_emits_batch_results():
    from demo.workers import BatchFetchWorker

    class FakeRemoteClient:
        def __init__(self, api_base_url, tunnel_cfg=None):
            self.api_base_url = api_base_url

        def track_batch(self, session_id, start_frame, batch_size):
            return {
                "ok": True,
                "results": [
                    {"frame_idx": start_frame, "bbox": [1, 2, 3, 4], "best_score": 0.9, "gate_weights": None}
                ],
            }

    worker = BatchFetchWorker(
        api_base_url="http://127.0.0.1:8010",
        session_id="session-1",
        start_frame=5,
        batch_size=12,
        model_key="full_gafm",
        log_path="test_demo_runtime.log",
        seq_name="demo-seq",
        tunnel_cfg=None,
    )
    worker.batch_ready = DummySignal()
    worker.error_raised = DummySignal()

    with patch("demo.workers.RemoteClient", FakeRemoteClient):
        worker.run()

    assert worker.error_raised.calls == []
    assert worker.batch_ready.calls == [
        (
            "full_gafm",
            5,
            [{"frame_idx": 5, "bbox": [1, 2, 3, 4], "best_score": 0.9, "gate_weights": None}],
        )
    ]


def test_batch_track_state_advances_sequentially():
    from demo.batch_utils import collect_batch_results

    class FakeRunner:
        def track(self, frame_idx):
            return {"bbox": [frame_idx, 0, 1, 1], "best_score": 0.5, "gate_weights": None}

    class FakeState:
        initialized = True
        current_frame = 0
        frame_count = 6
        runner = FakeRunner()

    state = FakeState()
    results = collect_batch_results(state, start_frame=1, batch_size=3)

    assert [item["frame_idx"] for item in results] == [1, 2, 3]
    assert state.current_frame == 3
