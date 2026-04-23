"""Append-only JSONL chat history writer, one file per session."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from .config import Config
from .logging_setup import get_logger

logger = get_logger(__name__)


class HistoryWriter:
    def __init__(self, config: Config):
        self.dir: Path = config.path("paths", "chat_history_dir")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(
        self,
        *,
        session_id: str,
        question: str,
        rewritten_query: str,
        expanded_queries: list[str],
        response: str,
        retrieved: list[tuple[Document, float]],
        model: str,
        config_snapshot: dict[str, Any],
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "question": question,
            "rewritten_query": rewritten_query,
            "expanded_queries": expanded_queries,
            "response": response,
            "retrieved_chunks": [
                {
                    "text": d.page_content,
                    "source": d.metadata.get("source"),
                    "chunk_index": d.metadata.get("chunk_index"),
                    "score": float(score),
                }
                for d, score in retrieved
            ],
            "model": model,
            "config_snapshot": config_snapshot,
        }
        path = self.dir / f"{session_id}.jsonl"
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        logger.debug("wrote history record to %s", path)
