"""Hybrid retriever: dense (Chroma) + sparse (BM25) merged with Reciprocal Rank Fusion.

The reranker is applied separately by rag_chain after this returns the fused pool.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from langchain_core.documents import Document

from . import bm25_store, vectorstore
from .bm25_store import BM25Store
from .config import Config
from .logging_setup import get_logger
from .timing import TimingReport

logger = get_logger(__name__)


@dataclass
class RetrievalTrace:
    """Diagnostic info for a single retrieval call."""
    queries: list[str]
    dense_hits: dict[str, list[tuple[str, float]]]   # query -> [(chunk_id, score)]
    sparse_hits: dict[str, list[tuple[str, float]]]
    fused: list[tuple[str, float]]                    # chunk_id -> RRF score


class HybridRetriever:
    def __init__(self, config: Config):
        self.config = config
        self.top_k_dense = int(config.get("retrieval", "top_k_dense", default=20))
        self.top_k_sparse = int(config.get("retrieval", "top_k_sparse", default=20))
        self.rrf_k = int(config.get("retrieval", "rrf_k", default=60))

        self._vectorstore = vectorstore.open_vectorstore(config)
        bm25 = bm25_store.load(config)
        if bm25 is None:
            raise RuntimeError(
                "BM25 index not found. Run `python ingest.py` before starting the server."
            )
        self._bm25: BM25Store = bm25

    # ---------- public ----------

    def retrieve(
        self,
        queries: list[str],
        timing: TimingReport | None = None,
    ) -> tuple[list[Document], RetrievalTrace]:
        """Run dense + sparse for each query, fuse via RRF. Returns candidate Documents."""
        chunk_map: dict[str, Document] = {}
        dense_hits: dict[str, list[tuple[str, float]]] = {}
        sparse_hits: dict[str, list[tuple[str, float]]] = {}
        rank_lists: list[list[str]] = []

        dense_total = 0.0
        sparse_total = 0.0

        for q in queries:
            t0 = time.perf_counter()
            dense = self._vectorstore.similarity_search_with_score(q, k=self.top_k_dense)
            dense_total += time.perf_counter() - t0
            d_ids: list[str] = []
            for doc, score in dense:
                cid = _chunk_id(doc)
                chunk_map[cid] = doc
                d_ids.append(cid)
            dense_hits[q] = [(_chunk_id(d), float(s)) for d, s in dense]
            rank_lists.append(d_ids)

            t0 = time.perf_counter()
            sparse = self._bm25.search(q, k=self.top_k_sparse)
            sparse_total += time.perf_counter() - t0
            s_ids: list[str] = []
            for doc, score in sparse:
                cid = _chunk_id(doc)
                chunk_map[cid] = doc
                s_ids.append(cid)
            sparse_hits[q] = [(_chunk_id(d), float(s)) for d, s in sparse]
            rank_lists.append(s_ids)

        t0 = time.perf_counter()
        fused_scores = _reciprocal_rank_fusion(rank_lists, k=self.rrf_k)
        fused_ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        fused_docs = [chunk_map[cid] for cid, _ in fused_ranked if cid in chunk_map]
        fuse_dt = time.perf_counter() - t0

        if timing is not None:
            timing.record("retrieve.dense", dense_total)
            timing.record("retrieve.sparse", sparse_total)
            timing.record("retrieve.fuse", fuse_dt)

        logger.info(
            "retrieval: queries=%d, dense+sparse unique chunks=%d, fused=%d "
            "(dense=%.0fms, sparse=%.0fms, fuse=%.0fms)",
            len(queries), len(chunk_map), len(fused_docs),
            dense_total * 1000, sparse_total * 1000, fuse_dt * 1000,
        )
        trace = RetrievalTrace(
            queries=list(queries),
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            fused=[(cid, float(score)) for cid, score in fused_ranked],
        )
        return fused_docs, trace


def _chunk_id(doc: Document) -> str:
    """Stable id for dedup / fusion. Prefer metadata; fall back to content hash."""
    meta = doc.metadata or {}
    src = meta.get("source", "?")
    idx = meta.get("chunk_index")
    if idx is not None:
        return f"{src}::{idx}"
    # fallback: use a short hash of content
    return f"{src}::{hash(doc.page_content) & 0xFFFFFFFF:08x}"


def _reciprocal_rank_fusion(rank_lists: list[list[str]], k: int) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return scores
