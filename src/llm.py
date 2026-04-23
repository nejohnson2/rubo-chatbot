"""Ollama HTTP client.

Exposes two entry points:
  - generate(): non-streaming, returns the full text
  - stream(): yields text chunks as they arrive
"""

from __future__ import annotations

import json
from typing import Iterator

import requests

from .config import Config
from .logging_setup import get_logger

logger = get_logger(__name__)


class OllamaClient:
    def __init__(self, config: Config):
        self.host = config.ollama_host
        self.model = config.ollama_model
        self.temperature = float(config.get("llm", "temperature", default=0.3))
        self.max_tokens = int(config.get("llm", "max_tokens", default=1024))
        self.timeout = int(config.get("llm", "request_timeout", default=300))

    # ---------- public API ----------

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        payload = self._payload(prompt, system=system, stream=False)
        url = f"{self.host}/api/generate"
        logger.debug("POST %s (non-stream, prompt_len=%d)", url, len(prompt))
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("response") or "").strip()

    def stream(self, prompt: str, *, system: str | None = None) -> Iterator[str]:
        payload = self._payload(prompt, system=system, stream=True)
        url = f"{self.host}/api/generate"
        logger.debug("POST %s (stream, prompt_len=%d)", url, len(prompt))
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
                chunk = obj.get("response")
                if chunk:
                    yield chunk
                if obj.get("done"):
                    break

    def reachable(self) -> tuple[bool, str]:
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=5)
            resp.raise_for_status()
            return True, "ok"
        except Exception as e:
            return False, str(e)

    # ---------- internals ----------

    def _payload(self, prompt: str, *, system: str | None, stream: bool) -> dict:
        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        if system:
            payload["system"] = system
        return payload
