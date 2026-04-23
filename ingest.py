"""Ingestion CLI: wipes existing indexes and rebuilds from data/source_documents.

Usage:
    python ingest.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone

from src import bm25_store, vectorstore
from src.chunking import chunk_documents
from src.config import load_config
from src.loaders import load_directory
from src.logging_setup import get_logger, setup_logging


def main() -> int:
    config = load_config()
    setup_logging(config)
    logger = get_logger("ingest")

    source_dir = config.path("ingestion", "source_dir")
    logger.info("=== starting ingestion ===")
    logger.info("source_dir=%s", source_dir)

    t0 = time.time()

    # 1) Wipe old indexes
    vectorstore.wipe(config)
    bm25_store.wipe(config)

    # 2) Load + chunk
    docs = load_directory(source_dir)
    if not docs:
        logger.error("no documents loaded; aborting ingestion")
        return 1

    source_counts = Counter(d.metadata.get("source", "?") for d in docs)
    logger.info("loaded %d raw documents across %d source file(s)",
                len(docs), len(source_counts))

    chunks = chunk_documents(docs, config)
    if not chunks:
        logger.error("chunking produced no chunks; aborting")
        return 1

    # 3) Vector store
    vectorstore.add_documents(config, chunks)

    # 4) BM25 store (same chunks, in order)
    bm25_store.build(chunks, config)

    # 5) Manifest
    manifest = {
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir),
        "files": sorted(source_counts.keys()),
        "file_count": len(source_counts),
        "raw_doc_count": len(docs),
        "chunk_count": len(chunks),
        "embedding_model": config.get("embeddings", "model"),
        "chunk_size": config.get("ingestion", "chunk_size"),
        "chunk_overlap": config.get("ingestion", "chunk_overlap"),
        "duration_seconds": round(time.time() - t0, 2),
    }
    manifest_path = config.path("paths", "ingest_manifest")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("wrote manifest: %s", manifest_path)

    logger.info("=== ingestion complete in %.2fs (%d chunks) ===",
                manifest["duration_seconds"], manifest["chunk_count"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
