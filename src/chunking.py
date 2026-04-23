"""Chunk raw Documents into retrieval-sized pieces with overlap."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Config
from .logging_setup import get_logger

logger = get_logger(__name__)


def chunk_documents(docs: list[Document], config: Config) -> list[Document]:
    size = int(config.get("ingestion", "chunk_size", default=1000))
    overlap = int(config.get("ingestion", "chunk_overlap", default=200))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        # Default separators work well for prose, markdown, and code.
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    for i, c in enumerate(chunks):
        c.metadata["chunk_index"] = i

    logger.info("chunked %d doc(s) -> %d chunk(s) [size=%d, overlap=%d]",
                len(docs), len(chunks), size, overlap)
    return chunks
