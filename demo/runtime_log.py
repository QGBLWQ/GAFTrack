from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class DemoRuntimeLogger:
    def __init__(self, log_path: str | Path):
        self.log_path = Path(log_path)

    def log(self, event: str, **fields: Any) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"timestamp": datetime.now().isoformat(timespec="seconds"), "event": event}
        payload.update(fields)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
