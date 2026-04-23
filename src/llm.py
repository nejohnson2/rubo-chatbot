"""Ollama HTTP client.

Two profiles:
  - build_main_client(config)  -> full-quality model used for the final KB answer.
  - build_aux_client(config)   -> small/fast model used for query rewrite and
                                   multi-query expansion. Falls back to the main
                                   model if no aux model is configured.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterator

import requests

from .config import Config
from .logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class OllamaClient:
    host: str
    model: str
    temperature: float
    max_tokens: int
    timeout: int
    label: str = "main"                  # for log lines
    think: bool | None = None            # None = omit; False disables reasoning on models that support the `think` flag
    reasoning_effort: str | None = None  # "low" | "medium" | "high" — honored by gpt-oss etc.

    # ---------- public API ----------

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        payload = self._payload(prompt, system=system, stream=False)
        url = f"{self.host}/api/generate"
        logger.debug("POST %s (%s, non-stream, prompt_len=%d)", url, self.label, len(prompt))
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("response") or "").strip()

    def stream(self, prompt: str, *, system: str | None = None) -> Iterator[str]:
        payload = self._payload(prompt, system=system, stream=True)
        url = f"{self.host}/api/generate"
        logger.debug("POST %s (%s, stream, prompt_len=%d)", url, self.label, len(prompt))
        response_chunks = 0
        thinking_chars = 0
        with requests.post(url, json=payload, timeout=self.timeout, stream=True) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("ollama stream: could not decode line: %r", line[:200])
                    continue
                if err := obj.get("error"):
                    logger.error("ollama stream reported error: %s", err)
                if thinking := obj.get("thinking"):
                    thinking_chars += len(thinking)
                chunk = obj.get("response")
                if chunk:
                    response_chunks += 1
                    yield chunk
                if obj.get("done"):
                    break
        if response_chunks == 0:
            logger.warning(
                "ollama stream produced 0 response chunks (model=%s, thinking_chars=%d); "
                "if this is a reasoning model, set llm.think=false or raise llm.max_tokens",
                self.model, thinking_chars,
            )

    def reachable(self) -> tuple[bool, str]:
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=5)
            resp.raise_for_status()
            return True, "ok"
        except Exception as e:
            return False, str(e)

    def warmup(self) -> bool:
        """Force Ollama to load the model into memory by generating one token.

        Returns True on success, False on failure (logged but non-fatal).
        """
        payload = {
            "model": self.model,
            "prompt": "ok",
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 1},
        }
        try:
            resp = requests.post(
                f"{self.host}/api/generate", json=payload, timeout=self.timeout,
            )
            resp.raise_for_status()
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("warmup failed for %s model=%s: %s", self.label, self.model, e)
            return False

    # ---------- internals ----------

    def _payload(self, prompt: str, *, system: str | None, stream: bool) -> dict:
        options: dict = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
        }
        if self.reasoning_effort:
            options["reasoning_effort"] = self.reasoning_effort
        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": options,
        }
        if system:
            payload["system"] = system
        if self.think is not None:
            payload["think"] = self.think
        return payload


# ---------- factories ----------

def build_main_client(config: Config) -> OllamaClient:
    return OllamaClient(
        host=config.ollama_host,
        model=config.ollama_model,
        temperature=float(config.get("llm", "temperature", default=0.3)),
        max_tokens=int(config.get("llm", "max_tokens", default=1024)),
        timeout=int(config.get("llm", "request_timeout", default=300)),
        label="main",
        think=config.get("llm", "think", default=None),
        reasoning_effort=config.get("llm", "reasoning_effort", default=None),
    )


def build_aux_client(config: Config) -> OllamaClient:
    aux_model = config.ollama_aux_model or config.ollama_model
    return OllamaClient(
        host=config.ollama_host,
        model=aux_model,
        temperature=float(config.get("llm", "aux_temperature", default=0.2)),
        max_tokens=int(config.get("llm", "aux_max_tokens", default=200)),
        timeout=int(config.get("llm", "aux_request_timeout", default=60)),
        label="aux",
    )
