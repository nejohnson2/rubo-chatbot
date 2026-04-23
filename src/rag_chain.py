"""Orchestrates a full RAG turn:

  user query  +  session history
       |
       v
  [query rewrite (LLM)]  ->  standalone query
       |
       v
  [multi-query expansion (optional)]  ->  [q0, q1, q2, ...]
       |
       v
  [hybrid retrieve: dense + sparse, RRF-fused]
       |
       v
  [rerank (cross-encoder) -> top_k]
       |
       v
  [render KB prompt + call Ollama]
       |
       v
  response + trace
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

from langchain_core.documents import Document

from .config import Config
from .history_writer import HistoryWriter
from .llm import OllamaClient, build_aux_client, build_main_client
from .logging_setup import get_logger
from .query_expansion import QueryExpander
from .reranker import build_reranker, rerank
from .retriever import HybridRetriever, RetrievalTrace
from .sessions import Session, SessionStore
from .timing import TimingReport

logger = get_logger(__name__)


@dataclass
class ChatResult:
    session_id: str
    response: str
    retrieved: list[tuple[Document, float]]
    rewritten_query: str
    expanded_queries: list[str]
    timing: TimingReport


@dataclass
class _Prepared:
    rewritten: str
    expanded: list[str]
    ranked: list[tuple[Document, float]]
    retrieval_trace: RetrievalTrace


class RagChain:
    def __init__(self, config: Config, sessions: SessionStore, history: HistoryWriter):
        self.config = config
        self.sessions = sessions
        self.history = history

        self.llm = build_main_client(config)
        self.aux_llm = build_aux_client(config)
        logger.info("ollama models: main=%s aux=%s", self.llm.model, self.aux_llm.model)
        self.reranker = build_reranker(config)
        self.expander = QueryExpander(config, self.aux_llm)

        # Retriever depends on ingestion output; boot cleanly even if missing.
        self._retriever: HybridRetriever | None = None
        self._retriever_error: str | None = None
        try:
            self._retriever = HybridRetriever(config)
        except Exception as e:  # noqa: BLE001
            self._retriever_error = str(e)
            logger.error("retriever unavailable at boot: %s", e)

        self.system_prompt_template = config.path("paths", "prompt_system").read_text(encoding="utf-8")
        self.rewrite_template = config.path("paths", "prompt_query_rewrite").read_text(encoding="utf-8")

        self.rerank_top_k = int(config.get("retrieval", "rerank_top_k", default=5))
        self.streaming_default = bool(config.get("streaming", "enabled", default=False))

    # ---------- public ----------

    def chat(self, question: str, session_id: str | None) -> ChatResult:
        timing = TimingReport()
        with timing.step("session"):
            session = self.sessions.get_or_create(session_id)
            self.sessions.append_user(session, question)

        prepared = self._prepare(question, session, timing)

        with timing.step("prompt_render"):
            prompt = self._render_prompt(question, prepared.ranked)

        logger.info("calling LLM (non-stream) for session=%s", session.session_id)
        with timing.step("llm_generate"):
            response = self.llm.generate(prompt).strip() or "(the library is quiet — I couldn't find an answer.)"

        with timing.step("history_write"):
            self.sessions.append_assistant(session, response)
            self._save(session, question, prepared, response)
            session.last_trace = self._build_trace(session, prepared)

        logger.info("timing session=%s | %s", session.session_id, timing.summary())

        return ChatResult(
            session_id=session.session_id,
            response=response,
            retrieved=prepared.ranked,
            rewritten_query=prepared.rewritten,
            expanded_queries=prepared.expanded,
            timing=timing,
        )

    def chat_stream(
        self, question: str, session_id: str | None
    ) -> tuple[Session, Iterator[str], "_StreamTail"]:
        """Streaming variant. Caller iterates tokens, then calls tail.finalize(full_text)."""
        timing = TimingReport()
        with timing.step("session"):
            session = self.sessions.get_or_create(session_id)
            self.sessions.append_user(session, question)

        prepared = self._prepare(question, session, timing)

        with timing.step("prompt_render"):
            prompt = self._render_prompt(question, prepared.ranked)

        logger.info("calling LLM (stream) for session=%s", session.session_id)
        token_iter = self.llm.stream(prompt)

        tail = _StreamTail(
            chain=self, session=session, question=question,
            prepared=prepared, timing=timing, stream_started=time.perf_counter(),
        )
        return session, token_iter, tail

    # ---------- internals ----------

    def is_ready(self) -> tuple[bool, str | None]:
        if self._retriever is None:
            return False, self._retriever_error or "retriever not initialized"
        return True, None

    def _prepare(self, question: str, session: Session, timing: TimingReport) -> _Prepared:
        if self._retriever is None:
            raise RuntimeError(self._retriever_error or "retriever not initialized")

        with timing.step("rewrite"):
            rewritten = self._rewrite_query(question, session)

        with timing.step("expand"):
            expanded = self.expander.expand(rewritten)

        with timing.step("retrieve"):
            fused_docs, trace = self._retriever.retrieve(expanded, timing=timing)

        if not fused_docs:
            logger.warning("no documents retrieved for query: %s", rewritten)
            return _Prepared(rewritten, expanded, [], trace)

        # Rerank against the rewritten query (not every expansion variant).
        with timing.step("rerank"):
            ranked = rerank(self.reranker, rewritten, fused_docs, self.rerank_top_k)

        if logger.isEnabledFor(10):  # DEBUG
            for i, (d, s) in enumerate(ranked):
                logger.debug(
                    "  rerank[%d] score=%.4f source=%s idx=%s",
                    i, s, d.metadata.get("source"), d.metadata.get("chunk_index"),
                )
        return _Prepared(rewritten, expanded, ranked, trace)

    def _rewrite_query(self, question: str, session: Session) -> str:
        history = self.sessions.history_text(session)
        if history == "(no prior turns)":
            return question  # nothing to rewrite against
        prompt = self.rewrite_template.format(history=history, question=question)
        try:
            raw = self.aux_llm.generate(prompt).strip()
        except Exception:
            logger.exception("query rewrite failed; using raw question")
            return question
        rewritten = raw.splitlines()[0].strip().strip('"').strip("'") if raw else ""
        if not rewritten:
            rewritten = question
        logger.info("query rewrite: %r -> %r", question, rewritten)
        return rewritten

    def _render_prompt(self, question: str, ranked: list[tuple[Document, float]]) -> str:
        if not ranked:
            context = "(The library shelves are empty right now.)"
        else:
            parts = []
            for doc, _score in ranked:
                src = doc.metadata.get("source", "unknown")
                parts.append(f"[source: {src}]\n{doc.page_content.strip()}")
            context = "\n\n---\n\n".join(parts)
        return self.system_prompt_template.format(context=context, question=question)

    def _save(
        self,
        session: Session,
        question: str,
        prepared: _Prepared,
        response: str,
    ) -> None:
        self.history.write(
            session_id=session.session_id,
            question=question,
            rewritten_query=prepared.rewritten,
            expanded_queries=prepared.expanded,
            response=response,
            retrieved=prepared.ranked,
            model=self.config.ollama_model,
            config_snapshot={
                "rerank_top_k": self.rerank_top_k,
                "query_expansion_enabled": self.expander.enabled,
                "query_expansion_n": self.expander.n,
                "chunk_size": self.config.get("ingestion", "chunk_size"),
                "chunk_overlap": self.config.get("ingestion", "chunk_overlap"),
            },
        )

    def _build_trace(self, session: Session, prepared: _Prepared) -> dict:
        rt = prepared.retrieval_trace
        return {
            "session_id": session.session_id,
            "rewritten_query": prepared.rewritten,
            "expanded_queries": prepared.expanded,
            "fused_top": rt.fused[:20],
            "dense_hits": {q: hits[:10] for q, hits in rt.dense_hits.items()},
            "sparse_hits": {q: hits[:10] for q, hits in rt.sparse_hits.items()},
            "rerank_top": [
                {
                    "source": d.metadata.get("source"),
                    "chunk_index": d.metadata.get("chunk_index"),
                    "score": float(s),
                    "preview": d.page_content[:240],
                }
                for d, s in prepared.ranked
            ],
        }


@dataclass
class _StreamTail:
    chain: RagChain
    session: Session
    question: str
    prepared: _Prepared
    timing: TimingReport
    stream_started: float
    first_token_at: float | None = None

    def note_first_token(self) -> None:
        if self.first_token_at is None:
            self.first_token_at = time.perf_counter()
            self.timing.record("llm_ttft", self.first_token_at - self.stream_started)

    def finalize(self, full_text: str) -> None:
        stream_dt = time.perf_counter() - self.stream_started
        self.timing.record("llm_stream_total", stream_dt)

        t0 = time.perf_counter()
        text = full_text.strip() or "(the library is quiet — I couldn't find an answer.)"
        self.chain.sessions.append_assistant(self.session, text)
        self.chain._save(self.session, self.question, self.prepared, text)
        self.session.last_trace = self.chain._build_trace(self.session, self.prepared)
        self.timing.record("history_write", time.perf_counter() - t0)

        logger.info("timing session=%s (stream) | %s",
                    self.session.session_id, self.timing.summary())
