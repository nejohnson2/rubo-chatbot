"""Embedding model factory (bge-large-en-v1.5 by default)."""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from .config import Config
from .logging_setup import get_logger

logger = get_logger(__name__)


def _resolve_device(preference: str) -> str:
    if preference and preference.lower() != "auto":
        return preference
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@lru_cache(maxsize=1)
def _cached(model_name: str, device: str, normalize: bool) -> HuggingFaceEmbeddings:
    logger.info("loading embedding model '%s' on device=%s (normalize=%s)",
                model_name, device, normalize)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": normalize},
    )


def build_embeddings(config: Config) -> HuggingFaceEmbeddings:
    model = config.get("embeddings", "model", default="BAAI/bge-large-en-v1.5")
    device = _resolve_device(config.get("embeddings", "device", default="auto"))
    normalize = bool(config.get("embeddings", "normalize", default=True))
    return _cached(model, device, normalize)
