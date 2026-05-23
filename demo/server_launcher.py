"""
One-click server launcher for the GAFTrack demo.

Manages SSH tunnel and remote demo_server lifecycle via subprocess.
"""
from __future__ import annotations

import subprocess
import time
from typing import Dict


SSH_BIN = "ssh"


class ServerLauncher:
    """Launch / teardown remote demo server + SSH tunnel."""

    def __init__(self, cfg: Dict):
        tunnel = cfg.get("ssh_tunnel", {})
        server = cfg.get("server_launch", {})

        self.host: str = tunnel.get("host", "")
        self.port: int = int(tunnel.get("port", 22))
        self.user: str = tunnel.get("user", "root")
        self.local_port: int = int(tunnel.get("local_port", 8010))
        self.remote_port: int = int(tunnel.get("remote_port", 8010))

        self.project_root: str = server.get("project_root", "/root/autodl-tmp/mplt_baseline/MPLT")
        self.python: str = server.get("python", "/root/miniconda3/bin/python3.8")
        self.config_path: str = server.get("config_path", "demo/config/server.yaml")

        self._tunnel_proc: subprocess.Popen | None = None

    # ------------------------------------------------------------------
    # connection info  (display-only)
    # ------------------------------------------------------------------
    def target_display(self) -> str:
        return f"{self.user}@{self.host}:{self.port}"

    def local_url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}"

    # ------------------------------------------------------------------
    # start
    # ------------------------------------------------------------------
    def start(self) -> bool:
        """Start the remote server and SSH tunnel. Return True on success."""
        # 1. Try tunnel first (server may already be running)
        if not self._start_tunnel():
            return False
        # 2. Check if server is already reachable
        if self._health_ok():
            return True
        # 3. Server not running — launch it
        self._stop_tunnel()
        if not self._start_server():
            return False
        if not self._start_tunnel():
            self._stop_server()
            return False
        return True

    # ------------------------------------------------------------------
    # stop
    # ------------------------------------------------------------------
    def stop(self):
        """Tear down tunnel and remote server."""
        self._stop_tunnel()
        self._stop_server()

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _ssh_flags(self) -> list:
        return [
            SSH_BIN,
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=10",
            "-p", str(self.port),
        ]

    def _ssh_dest(self) -> str:
        return f"{self.user}@{self.host}"

    def _remote(self, cmd: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            self._ssh_flags() + [self._ssh_dest(), cmd],
            capture_output=True, timeout=30,
        )

    def _start_server(self) -> bool:
        # Kill any existing server on the remote port
        self._remote(
            "pid=$(ps aux | grep demo_server.py | grep -v grep | awk '{print $2}'); "
            "[ -n \"$pid\" ] && kill -9 $pid 2>/dev/null; "
            "sleep 2; echo ok"
        )
        time.sleep(2)

        # Clear pycache and launch (</dev/null prevents SSH from hanging)
        self._remote(
            f"cd {self.project_root} && "
            f"rm -f demo/__pycache__/tracker_runner*.pyc; "
            f"nohup {self.python} demo/demo_server.py --config {self.config_path} "
            f"> demo_server.log 2>&1 </dev/null &"
        )
        time.sleep(3)

        # Poll until healthy (models take ~30s to load)
        return self._wait_ready(retries=24, delay=2.5)

    def _start_tunnel(self) -> bool:
        self._stop_tunnel()
        self._tunnel_proc = subprocess.Popen(
            self._ssh_flags()
            + ["-N", "-L", f"{self.local_port}:127.0.0.1:{self.remote_port}", self._ssh_dest()],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2)
        return self._tunnel_proc.poll() is None

    def _stop_server(self):
        try:
            self._remote(
                "pid=$(ps aux | grep demo_server.py | grep -v grep | awk '{print $2}'); "
                "[ -n \"$pid\" ] && kill -9 $pid 2>/dev/null; echo ok"
            )
        except Exception:
            pass

    def _stop_tunnel(self):
        if self._tunnel_proc is not None:
            try:
                self._tunnel_proc.terminate()
                self._tunnel_proc.wait(timeout=5)
            except Exception:
                self._tunnel_proc.kill()
            self._tunnel_proc = None

    def _health_ok(self) -> bool:
        import urllib.request, json
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{self.local_port}/health", method="GET"
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                return json.loads(resp.read().decode("utf-8")).get("ok", False)
        except Exception:
            return False

    def _wait_ready(self, retries: int = 24, delay: float = 2.5) -> bool:
        for _ in range(retries):
            if self._health_ok():
                return True
            time.sleep(delay)
        return False
