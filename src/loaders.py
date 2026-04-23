"""Document loaders. Dispatch by file extension to the right LangChain loader."""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from .logging_setup import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTS = {".pdf", ".docx", ".md", ".txt", ".markdown"}


def load_file(path: Path) -> list[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif ext == ".docx":
        docs = Docx2txtLoader(str(path)).load()
    elif ext in {".md", ".markdown", ".txt"}:
        docs = TextLoader(str(path), encoding="utf-8").load()
    else:
        raise ValueError(f"Unsupported file type: {ext} ({path})")

    # Normalize metadata: always carry the source filename (not the full path).
    for d in docs:
        d.metadata["source"] = path.name
    logger.debug("loaded %s -> %d doc(s)", path.name, len(docs))
    return docs


def load_directory(source_dir: Path) -> list[Document]:
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")
    files = sorted(
        p for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not files:
        logger.warning("no supported files found in %s", source_dir)
        return []
    logger.info("found %d file(s) to ingest in %s", len(files), source_dir)

    all_docs: list[Document] = []
    for f in files:
        try:
            all_docs.extend(load_file(f))
        except Exception:
            logger.exception("failed to load %s", f)
    return all_docs
