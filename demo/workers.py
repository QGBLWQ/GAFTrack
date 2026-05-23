from __future__ import annotations

import time

from PyQt5.QtCore import QThread, pyqtSignal

from demo.remote_client import RemoteClient
from demo.runtime_log import DemoRuntimeLogger


class StartupWorker(QThread):
    stage_changed = pyqtSignal(str)
    startup_ready = pyqtSignal(dict)
    startup_failed = pyqtSignal(str)

    def __init__(self, api_base_url: str, seq_name: str, bbox, compare_requested: bool, log_path: str, tunnel_cfg: dict | None = None):
        super().__init__()
        self.api_base_url = api_base_url
        self.seq_name = seq_name
        self.bbox = list(bbox)
        self.compare_requested = compare_requested
        self.logger = DemoRuntimeLogger(log_path)
        self.tunnel_cfg = tunnel_cfg

    def run(self) -> None:
        remote = RemoteClient(self.api_base_url, self.tunnel_cfg)
        try:
            self.stage_changed.emit("health")
            self.logger.log("startup_stage", stage="health", seq_name=self.seq_name, compare_requested=self.compare_requested)
            remote.health()

            self.stage_changed.emit("full_init")
            self.logger.log("startup_stage", stage="full_init", seq_name=self.seq_name)
            full_session = remote.create_session("full_gafm")
            remote.init_session(full_session, self.seq_name, self.bbox)

            result = {
                "seq_name": self.seq_name,
                "bbox": self.bbox,
                "sessions": {"full_gafm": full_session},
                "baseline_failed": False,
                "baseline_error": "",
            }

            if self.compare_requested:
                self.stage_changed.emit("baseline_init")
                self.logger.log("startup_stage", stage="baseline_init", seq_name=self.seq_name)
                try:
                    baseline_session = remote.create_session("baseline")
                    remote.init_session(baseline_session, self.seq_name, self.bbox)
                    result["sessions"]["baseline"] = baseline_session
                    self.logger.log("baseline_init_ok", seq_name=self.seq_name, session_id=baseline_session)
                except Exception as exc:
                    result["baseline_failed"] = True
                    result["baseline_error"] = str(exc)
                    self.logger.log("baseline_init_failed", seq_name=self.seq_name, error=str(exc))

            # Give background threads a head start before the first batch fetch
            time.sleep(1.5)

            self.logger.log(
                "startup_ready",
                seq_name=self.seq_name,
                sessions=result["sessions"],
                baseline_failed=result["baseline_failed"],
            )
            self.startup_ready.emit(result)
        except Exception as exc:
            self.logger.log("startup_failed", seq_name=self.seq_name, error=str(exc))
            self.startup_failed.emit(str(exc))


class BatchFetchWorker(QThread):
    batch_ready = pyqtSignal(str, int, list)
    error_raised = pyqtSignal(str, str)

    def __init__(self, api_base_url: str, session_id: str, start_frame: int, batch_size: int, model_key: str, log_path: str, seq_name: str, tunnel_cfg: dict | None = None):
        super().__init__()
        self.api_base_url = api_base_url
        self.session_id = session_id
        self.start_frame = start_frame
        self.batch_size = batch_size
        self.model_key = model_key
        self.logger = DemoRuntimeLogger(log_path)
        self.seq_name = seq_name
        self.tunnel_cfg = tunnel_cfg

    def run(self) -> None:
        last_error = None
        for attempt in range(3):
            try:
                remote = RemoteClient(self.api_base_url, self.tunnel_cfg)
                self.logger.log(
                    "batch_fetch_started",
                    seq_name=self.seq_name,
                    model_key=self.model_key,
                    session_id=self.session_id,
                    start_frame=self.start_frame,
                    batch_size=self.batch_size,
                    attempt=attempt + 1,
                )
                payload = remote.track_batch(self.session_id, self.start_frame, self.batch_size)
                results = payload.get("results", [])
                self.logger.log(
                    "batch_fetch_succeeded",
                    seq_name=self.seq_name,
                    model_key=self.model_key,
                    session_id=self.session_id,
                    start_frame=self.start_frame,
                    batch_size=self.batch_size,
                    result_count=len(results),
                )
                self.batch_ready.emit(self.model_key, self.start_frame, results)
                return
            except Exception as exc:
                last_error = exc
                self.logger.log(
                    "batch_fetch_retry",
                    seq_name=self.seq_name,
                    model_key=self.model_key,
                    session_id=self.session_id,
                    start_frame=self.start_frame,
                    batch_size=self.batch_size,
                    attempt=attempt + 1,
                    error=str(exc),
                )
                if attempt < 2:
                    self.msleep(1000 * (attempt + 1))
        self.logger.log(
            "batch_fetch_failed",
            seq_name=self.seq_name,
            model_key=self.model_key,
            session_id=self.session_id,
            start_frame=self.start_frame,
            batch_size=self.batch_size,
            error=str(last_error),
        )
        self.error_raised.emit(self.model_key, str(last_error))
