from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, Any
from uuid import uuid4


@dataclass
class SessionState:
    session_id: str
    model_key: str
    runner: Any
    seq_name: str | None = None
    frame_count: int = 0
    current_frame: int = 0
    initialized: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionManager:
    def __init__(self):
        self._sessions: Dict[str, SessionState] = {}

    def create(self, model_key: str, runner: Any) -> SessionState:
        session_id = uuid4().hex
        state = SessionState(session_id=session_id, model_key=model_key, runner=runner)
        self._sessions[session_id] = state
        return state

    def get(self, session_id: str) -> SessionState:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise KeyError(f"Unknown session_id: {session_id}") from None

    def remove(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
