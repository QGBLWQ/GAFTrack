from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from demo.config_loader import load_server_config
from demo.batch_utils import collect_batch_results
from demo.model_registry import ModelRegistry
from demo.sequence_loader import SequenceResolver
from demo.session_manager import SessionManager
from demo.tracker_runner import TrackerRunner


class DemoService:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.registry = ModelRegistry(config)
        self.registry.validate_paths()
        self.resolver = SequenceResolver(config["server"]["dataset_root"])
        self.sessions = SessionManager()
        self._pool_size = int(self.config["server"].get("model_pool_size", 2))
        self._pool: Dict[str, List[TrackerRunner]] = {}
        self._loading: Dict[str, int] = {}
        self._pool_lock = threading.Lock()
        self._preload_models()

    def _load_one_runner(self, model_key: str) -> TrackerRunner:
        params = self.registry.build_params(model_key)
        runner = TrackerRunner(params)
        print(f"[pool] runner created: {model_key} (USE_GATE={params.cfg.MODEL.GAFM.USE_GATE})")
        return runner

    def _preload_models(self) -> None:
        for model_key in self.config["models"]:
            self._pool[model_key] = []
            self._loading[model_key] = 0
            for _ in range(self._pool_size):
                self._replenish_async(model_key)

    def _replenish_async(self, model_key: str) -> None:
        with self._pool_lock:
            loading = self._loading.get(model_key, 0)
            ready = len(self._pool.get(model_key, []))
            if ready + loading >= self._pool_size:
                return
            self._loading[model_key] = loading + 1

        def _load_and_append():
            try:
                runner = self._load_one_runner(model_key)
                with self._pool_lock:
                    self._pool.setdefault(model_key, []).append(runner)
                    self._loading[model_key] = max(0, self._loading.get(model_key, 0) - 1)
                    new_ready = len(self._pool[model_key])
                print(f"[pool] replenish done: {model_key} (ready={new_ready})")
            except Exception as exc:
                with self._pool_lock:
                    self._loading[model_key] = max(0, self._loading.get(model_key, 0) - 1)
                print(f"[pool] failed to replenish {model_key}: {exc}")

        thread = threading.Thread(target=_load_and_append, daemon=True)
        thread.start()

    def handle_health(self) -> Dict[str, Any]:
        with self._pool_lock:
            pool_info = {}
            for k in self.config["models"]:
                ready = len(self._pool.get(k, []))
                loading = self._loading.get(k, 0)
                pool_info[k] = {"ready": ready, "loading": loading, "total": self._pool_size}
        return {
            "ok": True,
            "config_path": self.config["config_path"],
            "models": list(self.config["models"].keys()),
            "pool": pool_info,
        }

    def create_session(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        model_key = payload["model_key"]
        with self._pool_lock:
            pool = self._pool.setdefault(model_key, [])
            if pool:
                runner = pool.pop()
                from_pool = True
            else:
                runner = None
                from_pool = False
        if runner is None:
            runner = self._load_one_runner(model_key)
            from_pool = False
        with self._pool_lock:
            pool = self._pool.setdefault(model_key, [])
            remaining = len(pool)
        print(f"[pool] session create: {model_key} (from_pool={from_pool}, remaining={remaining})")
        state = self.sessions.create(model_key=model_key, runner=runner)
        return {"ok": True, "session_id": state.session_id}

    def close_session(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session_id = payload["session_id"]
        try:
            model_key = self.sessions.get(session_id).model_key
        except KeyError:
            return {"ok": True}
        self.sessions.remove(session_id)
        with self._pool_lock:
            ready = len(self._pool.get(model_key, []))
        print(f"[pool] session closed: {model_key} (ready={ready}, will replenish)")
        self._replenish_async(model_key)
        return {"ok": True}

    def init_session(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        state = self.sessions.get(payload["session_id"])
        seq_name = payload["seq_name"]
        init_bbox = payload["init_bbox"]
        sequence = self.resolver.resolve(seq_name)
        result = state.runner.initialize(sequence, init_bbox)
        state.seq_name = seq_name
        state.frame_count = sequence.frame_count
        state.current_frame = 0
        state.initialized = True
        return result

    def track_session(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        state = self.sessions.get(payload["session_id"])
        with state.lock:
            if not state.initialized:
                raise RuntimeError("Session not initialized")
            frame_idx = int(payload["frame_idx"])
            if frame_idx != state.current_frame + 1:
                raise RuntimeError(f"Expected next frame {state.current_frame + 1}, got {frame_idx}")
            result = state.runner.track(frame_idx)
            state.current_frame = frame_idx
            gw = result.get("gate_weights")
            if gw is not None and frame_idx <= 3:
                print(f"[track] {state.model_key} frame={frame_idx} gate={gw}")
        return result

    def track_batch_session(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        state = self.sessions.get(payload["session_id"])
        with state.lock:
            start_frame = int(payload["start_frame"])
            batch_size = int(payload["batch_size"])
            results = collect_batch_results(state, start_frame=start_frame, batch_size=batch_size)
        return {"ok": True, "results": results}



class DemoRequestHandler(BaseHTTPRequestHandler):
    service: DemoService = None  # type: ignore[assignment]

    def do_GET(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/health":
                self._send_json(200, self.service.handle_health())
                return
            self._send_json(404, {"ok": False, "error": "Not found"})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            payload = self._read_json()
            if parsed.path == "/session/create":
                result = self.service.create_session(payload)
            elif parsed.path == "/session/init":
                result = self.service.init_session(payload)
            elif parsed.path == "/session/track":
                result = self.service.track_session(payload)
            elif parsed.path == "/session/track_batch":
                result = self.service.track_batch_session(payload)
            elif parsed.path == "/session/close":
                result = self.service.close_session(payload)
            else:
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})

    def log_message(self, format, *args):
        return

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b"{}"
        return json.loads(body.decode("utf-8"))

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start demo inference server")
    parser.add_argument("--config", type=str, default=None, help="Path to server config yaml")
    args = parser.parse_args()

    config = load_server_config(args.config)
    service = DemoService(config)
    DemoRequestHandler.service = service
    host = config["server"]["host"]
    port = int(config["server"]["port"])
    server = ThreadingHTTPServer((host, port), DemoRequestHandler)

    def _shutdown(signum, frame):
        print("\nShutting down demo server...")
        server.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f"Demo server listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
