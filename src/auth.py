"""Simple X-API-Key header auth.

If API_KEY is unset in .env, auth is disabled and a warning is logged at startup.
"""

from __future__ import annotations

from functools import wraps

from flask import jsonify, request

from .config import Config
from .logging_setup import get_logger

logger = get_logger(__name__)


def build_auth(config: Config):
    expected = config.api_key
    if not expected:
        logger.warning("API_KEY not set; /chat will be unauthenticated (dev mode).")

    def require_api_key(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if not expected:
                return fn(*args, **kwargs)
            provided = request.headers.get("X-API-Key", "")
            if provided != expected:
                logger.warning("rejected request: bad or missing API key from %s", request.remote_addr)
                return jsonify({"error": "unauthorized"}), 401
            return fn(*args, **kwargs)
        return wrapper

    return require_api_key
