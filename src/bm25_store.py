"""BM25 sparse index built over the same chunks as the vector store.

Persisted to a single pickle so ingestion can rebuild it from scratch.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .config import Config
from .logging_setup import get_logger

logger = get_logger(__name__)


_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class BM25Store:
    bm25: BM25Okapi
    documents: list[Document]

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        toks = _tokenize(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        ranked = sorted(
            zip(self.documents, scores), key=lambda x: x[1], reverse=True
        )
        return ranked[:k]


def build(chunks: list[Document], config: Config) -> BM25Store:
    path = config.path("paths", "bm25_path")
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenized = [_tokenize(c.page_content) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    store = BM25Store(bm25=bm25, documents=chunks)
    with open(path, "wb") as f:
        pickle.dump(store, f)
    logger.info("built BM25 index over %d chunks -> %s", len(chunks), path)
    return store


def load(config: Config) -> BM25Store | None:
    path = config.path("paths", "bm25_path")
    if not path.exists():
        logger.warning("BM25 index not found at %s (run ingest.py first)", path)
        return None
    with open(path, "rb") as f:
        store = pickle.load(f)
    logger.info("loaded BM25 index from %s (%d chunks)", path, len(store.documents))
    return store


def wipe(config: Config) -> None:
    path = config.path("paths", "bm25_path")
    if path.exists():
        logger.info("removing BM25 index at %s", path)
        path.unlink()
