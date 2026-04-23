# KB — Library Chatbot (RAG)

KB is a Retrieval-Augmented Generation chatbot that plays the part of a friendly, pun-prone librarian. It answers questions grounded strictly in a configurable document collection, served as a small Flask API that an external client can call.

- **Generation**: [Ollama](https://ollama.com/) (default model `gpt-oss:120b`) — local or remote endpoint
- **Embeddings**: `BAAI/bge-large-en-v1.5` (HuggingFace)
- **Reranker**: `BAAI/bge-reranker-v2-m3` (cross-encoder)
- **Retrieval**: hybrid dense (ChromaDB) + sparse (BM25) with Reciprocal Rank Fusion
- **Query expansion**: LLM multi-query (configurable)
- **Framework**: Flask, LangChain, `sentence-transformers`, `rank_bm25`

---

## Contents
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Setup](#setup)
- [Ingesting documents](#ingesting-documents)
- [Running the server](#running-the-server)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Prompts](#prompts)
- [Project layout](#project-layout)
- [Storage & logs](#storage--logs)
- [Troubleshooting](#troubleshooting)

---

## Architecture

A single user turn flows through the stack like this:

```
  POST /chat
      |
      v
  SessionStore (in-memory)
      |                          history used only for query rewriting,
      v                          never injected into the generation prompt
  Query rewrite (LLM)  --->  standalone query
      |
      v
  Multi-query expansion (LLM)  --->  [q0, q1, q2, ...]
      |
      v
  Hybrid retrieval
     dense  -> Chroma (bge-large-en-v1.5)
     sparse -> BM25 (rank_bm25)
     fused  -> Reciprocal Rank Fusion
      |
      v
  Rerank (bge-reranker-v2-m3)  --->  top-k chunks
      |
      v
  Render KB system prompt + context + question
      |
      v
  Ollama generate (stream or full)
      |
      v
  JSONL history writer  +  response to caller
```

Ingestion is a separate, offline process. Running `python ingest.py` **wipes** the existing Chroma collection and BM25 index, then rebuilds both from scratch over every supported file in `data/source_documents/`.

---

## Requirements

- **Python** 3.11+ (developed and tested on 3.13)
- **Ollama** running somewhere reachable from this machine, with the model pulled:
  ```bash
  ollama pull gpt-oss:120b
  ```
- Disk space for the embedding model (~1.3 GB) and reranker (~2.3 GB) the first time they load from HuggingFace.
- macOS / Linux recommended. Apple Silicon is auto-detected (MPS); CUDA is auto-detected; otherwise CPU.

Supported source document formats: `.pdf`, `.docx`, `.md`, `.markdown`, `.txt`.

---

## Setup

```bash
# 1. Create + populate the virtual environment
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 2. Configure secrets / endpoints
cp .env.example .env
# then edit .env — see below
```

**`.env` fields** (all optional; sensible defaults if unset):

| Var | Purpose | Default |
| --- | --- | --- |
| `API_KEY` | If set, every non-`/health` endpoint requires `X-API-Key: <value>`. If blank, the API is open (dev mode). | _(unset)_ |
| `OLLAMA_HOST` | Ollama base URL — point this at a local daemon or a remote box. | `http://localhost:11434` |
| `OLLAMA_MODEL` | Main generation model (final KB answer). | `gpt-oss:120b` |
| `OLLAMA_AUX_MODEL` | Small/fast model used for query rewrite + multi-query expansion. Leave blank to reuse `OLLAMA_MODEL`. | `qwen2.5:7b` (via `config.yaml`) |
| `FLASK_HOST` | Override `api.host` from `config.yaml`. | _(unset)_ |
| `FLASK_PORT` | Override `api.port` from `config.yaml`. | _(unset)_ |

---

## Ingesting documents

1. Drop one or more supported files into `data/source_documents/`.
2. Run:
   ```bash
   .venv/bin/python ingest.py
   ```

This will:
- wipe `storage/chroma/` and delete `storage/bm25.pkl`
- load + chunk every file (defaults: 1000 chars / 200 overlap)
- embed chunks with `bge-large-en-v1.5` and persist to Chroma
- build a BM25 sparse index over the same chunks
- write `storage/ingest_manifest.json` with file list, chunk count, duration, etc.

First run downloads the embedding model, so expect a few minutes the first time. Subsequent runs are much faster.

**Re-ingesting:** just run `python ingest.py` again — it always starts from an empty slate.

---

## Running the server

```bash
.venv/bin/python app.py
```

Default bind is `127.0.0.1:8000`. At boot the server loads the embedding model, the reranker, and (if ingestion has been run) the BM25 + Chroma indexes. If indexes are missing, the server still starts so `/health` and `/stats` work; `/chat` will return `503` with a helpful message until you run `ingest.py`.

---

## API reference

All endpoints return JSON unless noted. All non-`/health` endpoints require `X-API-Key` **only if `API_KEY` is set in `.env`**.

### `POST /chat`

Submit a user query and receive KB's response.

**Request body**

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `query` | string | yes | The user's question. |
| `session_id` | string | no | Omit on the first turn; server returns a fresh id. Pass it back on follow-ups to retain conversational context for query rewriting. |
| `stream` | bool | no | Overrides `streaming.enabled` from `config.yaml`. |

**Non-streaming response**

```json
{
  "session_id": "a3c1f9...",
  "response": "Welcome to the Stony Brook libraries! ..."
}
```

**Streaming response** (Server-Sent Events, `text/event-stream`)

Three content event types are emitted; clients can listen to whichever fits:
- `event: session` — fires once at the start, carries the `session_id`.
- `event: token` — one per raw LLM token. Useful for live UI typing effects.
- `event: sentence` — one per complete sentence, buffered from the token stream. This is what voice / TTS clients should consume: splitting on sentence boundaries gives far better prosody than feeding individual tokens.
- `event: done` — marks the end of the stream.

```
event: session
data: {"session_id": "a3c1f9..."}

event: token
data: {"token": "Welcome"}

event: token
data: {"token": " to"}

...

event: sentence
data: {"sentence": "Welcome to the Stony Brook libraries!"}

event: sentence
data: {"sentence": "What are you curious about today?"}

event: done
data: {}
```

**Errors**
- `400` — missing/empty `query`
- `401` — bad or missing `X-API-Key` (only when auth is enabled)
- `503` — indexes not built yet (run `python ingest.py`)
- `500` — internal error (see logs)

### `GET /health`

Liveness + dependency status. No auth.

```json
{
  "status": "ok",
  "retriever_ready": true,
  "retriever_detail": null,
  "ollama": { "reachable": true, "detail": "ok", "host": "...", "model": "..." },
  "indexes": { "chroma_chunks": 123, "bm25_chunks": 123 }
}
```

### `GET /config`

Sanitized configuration dump (no secrets). Useful for verifying the running config matches expectations.

### `GET /stats`

```json
{
  "chroma_chunks": 123,
  "bm25_chunks": 123,
  "active_sessions": 2,
  "ingest_manifest": { "ingested_at": "...", "files": [...], "chunk_count": 123, ... },
  "ollama": { "reachable": true, "detail": "ok" }
}
```

### `GET /debug/last?session_id=...`

Full retrieval trace for the most recent turn of that session:
- the rewritten query,
- the expanded query variants,
- top dense + sparse hits per variant,
- RRF-fused top chunk ids,
- the reranker's final top-k with scores and text previews.

Returns `404` if the session is unknown or has no turns yet.

### Example requests

```bash
# First turn (no auth)
curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"query":"What kind of library is this?"}'

# Follow-up in same session
curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"query":"Tell me more.","session_id":"PUT_SESSION_ID_HERE"}'

# With API key
curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: YOUR_KEY' \
  -d '{"query":"How do I reserve a study room?"}'

# Streaming
curl -N -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"query":"Give me a pun about card catalogs.","stream":true}'

# Diagnostics
curl -s http://127.0.0.1:8000/health | python -m json.tool
curl -s http://127.0.0.1:8000/stats  | python -m json.tool
curl -s "http://127.0.0.1:8000/debug/last?session_id=..." | python -m json.tool
```

---

## Configuration

All behavior (as opposed to secrets) lives in [`config.yaml`](config.yaml). Key sections:

| Section | Field | Default | Meaning |
| --- | --- | --- | --- |
| `ingestion` | `source_dir` | `data/source_documents` | Where `ingest.py` reads from. |
| | `chunk_size` | `1000` | Character size of each chunk. |
| | `chunk_overlap` | `200` | Character overlap between adjacent chunks. |
| `embeddings` | `model` | `BAAI/bge-large-en-v1.5` | HuggingFace model id. |
| | `device` | `auto` | `auto` / `cpu` / `cuda` / `mps`. |
| | `normalize` | `true` | Normalize embeddings (recommended for BGE). |
| `retrieval` | `top_k_dense` | `20` | Candidates pulled from Chroma per query. |
| | `top_k_sparse` | `20` | Candidates pulled from BM25 per query. |
| | `rerank_top_k` | `5` | Chunks that make it into the final prompt. |
| | `rrf_k` | `60` | RRF constant; higher = less rank bias. |
| `reranker` | `model` | `BAAI/bge-reranker-v2-m3` | Cross-encoder model id. |
| `query_expansion` | `enabled` | `true` | Turn multi-query expansion on/off. |
| | `num_variants` | `3` | How many paraphrases the LLM should produce. |
| `llm` | `temperature` | `0.3` | Main-model sampling temperature. |
| | `max_tokens` | `1024` | Max tokens per main-model response (maps to Ollama `num_predict`). |
| | `request_timeout` | `300` | Seconds before HTTP timeout on main-model calls. |
| | `aux_model` | `qwen2.5:7b` | Small/fast model used for query rewrite + multi-query expansion. Override via `OLLAMA_AUX_MODEL`. If unset, the main model is reused. |
| | `aux_temperature` | `0.2` | Aux-model sampling temperature. |
| | `aux_max_tokens` | `200` | Max tokens per aux call — kept tight because rewrites and query variants are short. |
| | `aux_request_timeout` | `60` | Seconds before HTTP timeout on aux-model calls. |
| `session` | `history_turns` | `6` | How many prior turns to feed into the query-rewrite step. |
| `streaming` | `enabled` | `false` | Default streaming behavior when `stream` is omitted. |
| `api` | `host` / `port` | `127.0.0.1` / `8000` | Flask bind. |
| `logging` | `level` | `INFO` | Root log level. |

**History is used only for query rewriting** — prior turns are never copied into the generation prompt. This keeps the context window focused on retrieved passages and prevents conversational drift from polluting answers.

---

## Prompts

Prompts are plain text files in `prompts/` so they can be iterated without touching code.

- [`prompts/kb_system.txt`](prompts/kb_system.txt) — KB's persona, grounding rules, and the `{context}` / `{question}` placeholders.
- [`prompts/query_rewrite.txt`](prompts/query_rewrite.txt) — rewrites a follow-up into a standalone search query using `{history}` and `{question}`.
- [`prompts/multi_query.txt`](prompts/multi_query.txt) — produces `{n}` paraphrases of `{question}` for expansion.

Edit these files and restart the server to pick up changes.

---

## Project layout

```
rubo-chatbot/
├── .env.example
├── .gitignore
├── README.md
├── config.yaml
├── requirements.txt
├── app.py                        # Flask entrypoint
├── ingest.py                     # CLI: wipe + rebuild indexes
├── prompts/
│   ├── kb_system.txt
│   ├── query_rewrite.txt
│   └── multi_query.txt
├── data/
│   └── source_documents/         # your source files go here
├── storage/                      # generated at runtime
│   ├── chroma/
│   ├── bm25.pkl
│   ├── ingest_manifest.json
│   └── chat_history/<session_id>.jsonl
├── logs/                         # rotating log files
└── src/
    ├── auth.py                   # X-API-Key decorator
    ├── bm25_store.py             # sparse index build/load
    ├── chunking.py               # RecursiveCharacterTextSplitter
    ├── config.py                 # YAML + .env loader
    ├── embeddings.py             # HF embeddings (bge-large-en-v1.5)
    ├── history_writer.py         # JSONL per-session writer
    ├── llm.py                    # Ollama HTTP client (stream + non-stream)
    ├── loaders.py                # pdf/docx/md/txt dispatch
    ├── logging_setup.py          # rotating file + stdout handlers
    ├── query_expansion.py        # multi-query paraphrasing
    ├── rag_chain.py              # orchestrator (the brain)
    ├── reranker.py               # bge-reranker-v2-m3 cross-encoder
    ├── retriever.py              # hybrid + RRF
    ├── sessions.py               # in-memory session store
    └── vectorstore.py            # Chroma wrapper
```

---

## Storage & logs

- **Chroma DB** lives at `storage/chroma/`. Deleted and recreated on every `ingest.py` run.
- **BM25 index** is a single pickle at `storage/bm25.pkl` containing the tokenized corpus and the fitted `BM25Okapi`.
- **Ingest manifest** at `storage/ingest_manifest.json` records what was ingested, when, and with which embedding model / chunking params.
- **Chat history** is append-only JSONL at `storage/chat_history/<session_id>.jsonl`. Each record includes timestamp, session id, raw question, rewritten query, expanded queries, final response, retrieved chunks (text + source + score), the Ollama model, and a snapshot of the retrieval config used.
- **Logs** rotate at `logs/app.log` (10 MB × 5 backups by default); everything is also mirrored to stdout.

Sessions themselves live in process memory and disappear on restart. The JSONL files are your durable conversation record.

---

## Troubleshooting

**`/chat` returns 503 "retriever not ready"**
You haven't run ingestion yet (or `storage/bm25.pkl` is missing). Run `python ingest.py`.

**`/health` shows `ollama.reachable: false`**
The server can't reach `OLLAMA_HOST`. Check the URL in `.env`, confirm the daemon is running (`ollama serve`), and that the model is pulled (`ollama list`). For remote Ollama, verify the box is reachable from the machine running KB (firewall, VPN).

**First query is slow**
The reranker downloads on first use (~2 GB). Subsequent calls reuse the cached model. The embedding model is already warm after ingestion.

**Changing retrieval knobs doesn't seem to matter**
Most changes in `config.yaml` take effect on server restart. Changes to chunking or the embedding model require re-running `ingest.py` to regenerate the indexes.

**Responses feel ungrounded or hallucinated**
Check the retrieval trace with `GET /debug/last?session_id=...`. If the chunks aren't on-topic, try:
- increasing `top_k_dense` / `top_k_sparse`,
- adjusting `chunk_size` / `chunk_overlap` and re-ingesting,
- enabling or increasing `query_expansion.num_variants`.

**I want to add a new document format**
Add a branch to `load_file` in [`src/loaders.py`](src/loaders.py) and add the extension to `SUPPORTED_EXTS`.
