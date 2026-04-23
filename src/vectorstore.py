"""Chroma persistent vector store wrapper."""

from __future__ import annotations

import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .config import Config
from .embeddings import build_embeddings
from .logging_setup import get_logger

logger = get_logger(__name__)


def open_vectorstore(config: Config) -> Chroma:
    chroma_dir = config.path("paths", "chroma_dir")
    collection = config.get("paths", "chroma_collection", default="kb_library")
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection,
        embedding_function=build_embeddings(config),
        persist_directory=str(chroma_dir),
    )


def wipe(config: Config) -> None:
    chroma_dir = config.path("paths", "chroma_dir")
    if chroma_dir.exists():
        logger.info("wiping chroma dir: %s", chroma_dir)
        shutil.rmtree(chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)


def add_documents(config: Config, chunks: list[Document]) -> Chroma:
    vs = open_vectorstore(config)
    if not chunks:
        logger.warning("no chunks to add to vector store")
        return vs
    logger.info("embedding + indexing %d chunks into Chroma", len(chunks))
    vs.add_documents(chunks)
    return vs


def count(config: Config) -> int:
    try:
        vs = open_vectorstore(config)
        return vs._collection.count()  # type: ignore[attr-defined]
    except Exception:
        logger.exception("failed to count chroma collection")
        return 0
