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

    def _start_server(self) -> bool:
        # Kill old server first, then launch new one
        kill_cmd = (
            f"/root/miniconda3/bin/python3.8 -c \""
            f"import os,signal;"
            f"[os.kill(int(p.split()[1]),signal.SIGKILL) "
            f"for p in os.popen('ps aux|grep demo_server|grep -v grep').read().strip().split(chr(10)) "
            f"if p.strip()]\" 2>/dev/null"
        )
        subprocess.run(
            self._ssh_flags() + [self._ssh_dest(), kill_cmd],
            capture_output=True, timeout=15,
        )
        time.sleep(2)

        launch_cmd = (
            f"cd {self.project_root} && "
            f"rm -f demo/__pycache__/tracker_runner*.pyc && "
            f"nohup {self.python} demo/demo_server.py --config {self.config_path} "
            f"> demo_server.log 2>&1 &"
        )
        result = subprocess.run(
            self._ssh_flags() + [self._ssh_dest(), launch_cmd],
            capture_output=True, timeout=15,
        )
        if result.returncode != 0:
            return False

        # Wait for server to be ready
        return self._wait_ready(retries=20, delay=3.0)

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
        kill_cmd = (
            f"/root/miniconda3/bin/python3.8 -c \""
            f"import os,signal;"
            f"[os.kill(int(p.split()[1]),signal.SIGKILL) "
            f"for p in os.popen('ps aux|grep demo_server|grep -v grep').read().strip().split(chr(10)) "
            f"if p.strip()]\" 2>/dev/null"
        )
        try:
            subprocess.run(
                self._ssh_flags() + [self._ssh_dest(), kill_cmd],
                capture_output=True, timeout=15,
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

    def _wait_ready(self, retries: int = 20, delay: float = 3.0) -> bool:
        import urllib.request, json
        url = f"http://127.0.0.1:{self.local_port}/health"
        for _ in range(retries):
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("ok"):
                        return True
            except Exception:
                pass
            time.sleep(delay)
        return False
