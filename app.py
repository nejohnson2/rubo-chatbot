"""Flask entrypoint for the KB chatbot API.

Endpoints:
  POST /chat                - submit a user query, get KB's response
  GET  /health              - liveness + Ollama reachability
  GET  /config              - sanitized config dump
  GET  /stats               - chunk/doc counts + ingest manifest
  GET  /debug/last?session_id=...  - last turn's retrieval trace

Run:
  python app.py
"""

from __future__ import annotations

import json
import time

from flask import Flask, Response, jsonify, request, stream_with_context

from src import bm25_store, vectorstore
from src.auth import build_auth
from src.config import load_config
from src.history_writer import HistoryWriter
from src.logging_setup import get_logger, setup_logging
from src.rag_chain import RagChain
from src.sessions import SessionStore


def create_app():
    config = load_config()
    setup_logging(config)
    logger = get_logger("app")
    logger.info("=== booting KB chatbot API ===")
    logger.info("ollama host=%s model=%s", config.ollama_host, config.ollama_model)

    sessions = SessionStore(config)
    history_writer = HistoryWriter(config)
    rag = RagChain(config, sessions, history_writer)

    app = Flask(__name__)
    require_api_key = build_auth(config)

    streaming_default = bool(config.get("streaming", "enabled", default=False))

    # ---------- /chat ----------
    @app.post("/chat")
    @require_api_key
    def chat():
        body = request.get_json(silent=True) or {}
        question = (body.get("query") or "").strip()
        if not question:
            return jsonify({"error": "missing 'query'"}), 400

        session_id = body.get("session_id")
        stream = body.get("stream", streaming_default)

        logger.info("POST /chat session=%s stream=%s query=%r",
                    session_id or "(new)", bool(stream), question[:200])

        ready, detail = rag.is_ready()
        if not ready:
            logger.warning("POST /chat not ready: %s", detail)
            return jsonify({
                "error": "retriever not ready — run `python ingest.py` first",
                "detail": detail,
            }), 503

        t0 = time.time()
        try:
            if stream:
                return _stream_response(rag, question, session_id)

            result = rag.chat(question, session_id)
            logger.info("POST /chat ok session=%s http_dur=%.2fs resp_len=%d | %s",
                        result.session_id, time.time() - t0,
                        len(result.response), result.timing.summary())
            return jsonify({
                "session_id": result.session_id,
                "response": result.response,
            })
        except Exception:
            logger.exception("POST /chat failed")
            return jsonify({"error": "internal error"}), 500

    # ---------- /health ----------
    @app.get("/health")
    def health():
        ollama_ok, ollama_detail = rag.llm.reachable()
        bm25 = bm25_store.load(config) if _bm25_exists(config) else None
        ready, ready_detail = rag.is_ready()
        return jsonify({
            "status": "ok",
            "retriever_ready": ready,
            "retriever_detail": ready_detail,
            "ollama": {"reachable": ollama_ok, "detail": ollama_detail,
                       "host": config.ollama_host, "model": config.ollama_model},
            "indexes": {
                "chroma_chunks": vectorstore.count(config),
                "bm25_chunks": len(bm25.documents) if bm25 else 0,
            },
        })

    # ---------- /config ----------
    @app.get("/config")
    @require_api_key
    def config_dump():
        return jsonify(config.sanitized())

    # ---------- /stats ----------
    @app.get("/stats")
    @require_api_key
    def stats():
        manifest_path = config.path("paths", "ingest_manifest")
        manifest = None
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ollama_ok, ollama_detail = rag.llm.reachable()
        return jsonify({
            "chroma_chunks": vectorstore.count(config),
            "bm25_chunks": _bm25_count(config),
            "active_sessions": len(sessions._sessions),  # noqa: SLF001
            "ingest_manifest": manifest,
            "ollama": {"reachable": ollama_ok, "detail": ollama_detail},
        })

    # ---------- /debug/last ----------
    @app.get("/debug/last")
    @require_api_key
    def debug_last():
        sid = request.args.get("session_id", "").strip()
        if not sid:
            return jsonify({"error": "missing session_id query param"}), 400
        sess = sessions._sessions.get(sid)  # noqa: SLF001
        if not sess or not sess.last_trace:
            return jsonify({"error": "no trace for this session"}), 404
        return jsonify(sess.last_trace)

    return app, config, logger


def _stream_response(rag: RagChain, question: str, session_id):
    session, token_iter, tail = rag.chat_stream(question, session_id)
    collected: list[str] = []

    def gen():
        # Send session_id as the first SSE event so the client has it.
        yield f"event: session\ndata: {json.dumps({'session_id': session.session_id})}\n\n"
        try:
            for tok in token_iter:
                tail.note_first_token()
                collected.append(tok)
                yield f"event: token\ndata: {json.dumps({'token': tok})}\n\n"
        except Exception as e:  # noqa: BLE001
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
        finally:
            tail.finalize("".join(collected))
            yield "event: done\ndata: {}\n\n"

    return Response(
        stream_with_context(gen()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _bm25_exists(config) -> bool:
    return config.path("paths", "bm25_path").exists()


def _bm25_count(config) -> int:
    store = bm25_store.load(config) if _bm25_exists(config) else None
    return len(store.documents) if store else 0


if __name__ == "__main__":
    app, config, logger = create_app()
    host = config.get("api", "host", default="127.0.0.1")
    port = int(config.get("api", "port", default=8000))
    logger.info("serving on %s:%d", host, port)
    app.run(host=host, port=port, debug=False, threaded=True)
