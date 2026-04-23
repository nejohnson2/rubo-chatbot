"""Multi-query expansion: LLM produces N paraphrases of the rewritten query."""

from __future__ import annotations

from .config import Config
from .llm import OllamaClient
from .logging_setup import get_logger

logger = get_logger(__name__)


class QueryExpander:
    def __init__(self, config: Config, llm: OllamaClient):
        self.config = config
        self.llm = llm
        self.enabled = bool(config.get("query_expansion", "enabled", default=True))
        self.n = int(config.get("query_expansion", "num_variants", default=3))
        self.template = config.path("paths", "prompt_multi_query").read_text(encoding="utf-8")

    def expand(self, query: str) -> list[str]:
        """Return the list of queries to use for retrieval (always includes the original)."""
        if not self.enabled or self.n <= 0:
            return [query]

        prompt = self.template.format(question=query, n=self.n)
        try:
            raw = self.llm.generate(prompt)
        except Exception:
            logger.exception("query expansion LLM call failed; falling back to original query only")
            return [query]

        variants: list[str] = []
        for line in raw.splitlines():
            s = line.strip().lstrip("-*0123456789. ").strip('"').strip("'").strip()
            if s and s.lower() != query.lower():
                variants.append(s)

        variants = variants[: self.n]
        logger.debug("query expansion produced %d variant(s): %s", len(variants), variants)
        return [query] + variants
