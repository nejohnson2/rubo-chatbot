"""In-memory session store.

Each session holds a bounded deque of turns. History is used for query rewriting
only (per product decision); it is NOT injected into the generation prompt.
"""

from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Deque

from .config import Config
from .logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class Session:
    session_id: str
    turns: Deque[Turn] = field(default_factory=deque)
    last_trace: dict | None = None  # for /debug/last


class SessionStore:
    def __init__(self, config: Config):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        # We keep 2*N Turn entries (each user+assistant counts as a turn pair).
        self._max_turns = int(config.get("session", "history_turns", default=6)) * 2

    def get_or_create(self, session_id: str | None) -> Session:
        with self._lock:
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]
            sid = session_id or uuid.uuid4().hex
            session = Session(session_id=sid, turns=deque(maxlen=self._max_turns))
            self._sessions[sid] = session
            logger.info("session created: %s", sid)
            return session

    def append_user(self, session: Session, content: str) -> None:
        session.turns.append(Turn("user", content))

    def append_assistant(self, session: Session, content: str) -> None:
        session.turns.append(Turn("assistant", content))

    def history_text(self, session: Session) -> str:
        """Format prior turns for inclusion in the query-rewrite prompt."""
        lines = []
        # All turns except the last (which is the current user message)
        prior = list(session.turns)[:-1] if session.turns else []
        for t in prior:
            who = "Visitor" if t.role == "user" else "KB"
            lines.append(f"{who}: {t.content}")
        return "\n".join(lines) if lines else "(no prior turns)"
