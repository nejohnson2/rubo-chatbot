"""Cross-encoder reranker (BAAI/bge-reranker-v2-m3 by default)."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from .config import Config
from .embeddings import _resolve_device  # reuse device resolver
from .logging_setup import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _cached(model_name: str, device: str) -> CrossEncoder:
    logger.info("loading reranker model '%s' on device=%s", model_name, device)
    return CrossEncoder(model_name, device=device)


def build_reranker(config: Config) -> CrossEncoder:
    model = config.get("reranker", "model", default="BAAI/bge-reranker-v2-m3")
    device = _resolve_device(config.get("reranker", "device", default="auto"))
    return _cached(model, device)


def rerank(
    reranker: CrossEncoder,
    query: str,
    candidates: list[Document],
    top_k: int,
) -> list[tuple[Document, float]]:
    if not candidates:
        return []
    pairs = [(query, c.page_content) for c in candidates]
    scores = reranker.predict(pairs, convert_to_numpy=True)
    ranked = sorted(zip(candidates, scores.tolist()), key=lambda x: x[1], reverse=True)
    logger.debug("reranked %d candidates -> returning top %d", len(candidates), top_k)
    return ranked[:top_k]
