"""Sentence splitter for streaming LLM output.

Fed one token (or chunk) at a time via `push()`. Emits complete sentences as
soon as a sentence-ending boundary is seen. `flush()` returns any trailing
text left in the buffer when the stream ends.

Heuristic: split after `.`, `?`, or `!` (optionally followed by one closing
quote/bracket) when followed by whitespace. This can mis-split on
abbreviations like "Dr. Smith", but that is acceptable for TTS delivery —
a tiny extra pause at a false boundary is fine, and common abbreviations
are rare in librarian-style answers.
"""

from __future__ import annotations

import re


_SENT_END = re.compile(r'[.!?](?:["\'\)\]])?\s')


class SentenceBuffer:
    def __init__(self):
        self._buf = ""

    def push(self, chunk: str) -> list[str]:
        """Append `chunk` and return any complete sentences now available."""
        self._buf += chunk
        out: list[str] = []
        while True:
            m = _SENT_END.search(self._buf)
            if not m:
                break
            sentence = self._buf[: m.end()].strip()
            self._buf = self._buf[m.end():]
            if sentence:
                out.append(sentence)
        return out

    def flush(self) -> str | None:
        """Return any trailing text left in the buffer (no terminator needed)."""
        remainder = self._buf.strip()
        self._buf = ""
        return remainder or None
