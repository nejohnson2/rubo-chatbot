"""Configuration loader: merges config.yaml with .env overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=dict)

    # Resolved secrets / env values
    api_key: str | None = None
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "gpt-oss:120b"
    ollama_aux_model: str | None = None  # falls back to ollama_model if unset

    def get(self, *keys: str, default: Any = None) -> Any:
        node: Any = self.raw
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def path(self, *keys: str) -> Path:
        value = self.get(*keys)
        if value is None:
            raise KeyError(f"Missing path config: {'.'.join(keys)}")
        p = Path(value)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p

    def sanitized(self) -> dict[str, Any]:
        """Config dump safe to return over the API (no secrets)."""
        return {
            "config": self.raw,
            "ollama_host": self.ollama_host,
            "ollama_model": self.ollama_model,
            "ollama_aux_model": self.ollama_aux_model or self.ollama_model,
            "auth_enabled": bool(self.api_key),
        }


def load_config(config_path: str | Path | None = None) -> Config:
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = Config(raw=raw)
    cfg.api_key = os.getenv("API_KEY") or None
    cfg.ollama_host = os.getenv("OLLAMA_HOST", cfg.ollama_host).rstrip("/")
    cfg.ollama_model = os.getenv("OLLAMA_MODEL", cfg.ollama_model)
    # Aux model: env > config.yaml > None (fall back to main at use-site)
    env_aux = os.getenv("OLLAMA_AUX_MODEL")
    yaml_aux = raw.get("llm", {}).get("aux_model") if isinstance(raw.get("llm"), dict) else None
    cfg.ollama_aux_model = (env_aux or yaml_aux or None) or None

    # Optional env overrides for API bind
    if os.getenv("FLASK_HOST"):
        cfg.raw.setdefault("api", {})["host"] = os.environ["FLASK_HOST"]
    if os.getenv("FLASK_PORT"):
        cfg.raw.setdefault("api", {})["port"] = int(os.environ["FLASK_PORT"])

    return cfg
