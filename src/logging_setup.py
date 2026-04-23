"""Centralized logging setup.

All modules get a logger via `get_logger(__name__)`. Call `setup_logging(config)`
once at process startup (from app.py or ingest.py).
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

from .config import Config, PROJECT_ROOT


_LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
_configured = False


def setup_logging(config: Config) -> None:
    global _configured
    if _configured:
        return

    level_name = str(config.get("logging", "level", default="INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)

    log_file = config.get("logging", "file", default="logs/app.log")
    log_path = Path(log_file)
    if not log_path.is_absolute():
        log_path = PROJECT_ROOT / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    max_bytes = int(config.get("logging", "max_bytes", default=10 * 1024 * 1024))
    backups = int(config.get("logging", "backup_count", default=5))

    formatter = logging.Formatter(_LOG_FORMAT)

    root = logging.getLogger()
    root.setLevel(level)
    # Clear any default handlers (e.g. Flask/werkzeug may add one later; we keep ours)
    for h in list(root.handlers):
        root.removeHandler(h)

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    file_handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=max_bytes, backupCount=backups, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Tone down noisy libs
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

    _configured = True
    logging.getLogger(__name__).info("logging initialized (level=%s, file=%s)", level_name, log_path)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
