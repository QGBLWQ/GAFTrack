from __future__ import annotations

import json
from typing import Any, Dict, List
from urllib import error, request


def _build_tunnel_command(tunnel_cfg: dict | None, local_port: int) -> str:
    if tunnel_cfg is None:
        return f"ssh -N -L {local_port}:127.0.0.1:{local_port} -p <port> <user>@<host>"
    host = tunnel_cfg.get("host", "127.0.0.1")
    port = tunnel_cfg.get("port", 22)
    user = tunnel_cfg.get("user", "root")
    remote = tunnel_cfg.get("remote_port", local_port)
    return f"ssh -N -L {local_port}:127.0.0.1:{remote} -p {port} {user}@{host}"


class RemoteClient:
    def __init__(self, api_base_url: str, tunnel_cfg: dict | None = None):
        self.api_base_url = api_base_url.rstrip("/")
        self._tunnel_cfg = tunnel_cfg
        self._local_port = int(api_base_url.rsplit(":", 1)[-1].rstrip("/"))

    @property
    def tunnel_command(self) -> str:
        return _build_tunnel_command(self._tunnel_cfg, self._local_port)

    def health(self) -> Dict[str, Any]:
        return self._get("/health")

    def create_session(self, model_key: str) -> str:
        payload = self._post("/session/create", {"model_key": model_key})
        return payload["session_id"]

    def init_session(self, session_id: str, seq_name: str, init_bbox: List[float]) -> Dict[str, Any]:
        return self._post("/session/init", {"session_id": session_id, "seq_name": seq_name, "init_bbox": init_bbox})

    def track(self, session_id: str, frame_idx: int) -> Dict[str, Any]:
        return self._post("/session/track", {"session_id": session_id, "frame_idx": frame_idx})

    def track_batch(self, session_id: str, start_frame: int, batch_size: int) -> Dict[str, Any]:
        return self._post(
            "/session/track_batch",
            {"session_id": session_id, "start_frame": start_frame, "batch_size": batch_size},
        )

    def close(self, session_id: str) -> Dict[str, Any]:
        return self._post("/session/close", {"session_id": session_id})

    def _get(self, path: str) -> Dict[str, Any]:
        req = request.Request(self.api_base_url + path, method="GET")
        try:
            with request.urlopen(req, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.URLError as exc:
            raise RuntimeError(
                f"无法连接到演示服务：{self.api_base_url}。如果你使用 SSH 隧道，请先执行：{self.tunnel_command}"
            ) from exc

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self.api_base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except error.URLError as exc:
            raise RuntimeError(
                f"无法连接到演示服务：{self.api_base_url}。如果你使用 SSH 隧道，请先执行：{self.tunnel_command}"
            ) from exc
        if not body.get("ok", True) and "error" in body:
            raise RuntimeError(body["error"])
        return body
