"""Per-request timing instrumentation.

Usage:
    report = TimingReport()
    with report.step("rewrite"):
        ...
    logger.info("done: %s", report.summary())
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field


logger = logging.getLogger(__name__)


@dataclass
class TimingReport:
    steps: list[tuple[str, float]] = field(default_factory=list)
    _started: float = field(default_factory=time.perf_counter)

    @contextmanager
    def step(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.steps.append((name, dt))
            logger.debug("  step %-22s %7.3f s", name, dt)

    def record(self, name: str, seconds: float) -> None:
        """Record a step whose duration was measured externally (e.g. streaming)."""
        self.steps.append((name, seconds))
        logger.debug("  step %-22s %7.3f s", name, seconds)

    def total_seconds(self) -> float:
        return time.perf_counter() - self._started

    def summary(self) -> str:
        parts = [f"total={self.total_seconds():.3f}s"]
        parts.extend(f"{n}={s:.3f}s" for n, s in self.steps)
        return " | ".join(parts)

    def as_dict(self) -> dict:
        return {
            "total_s": round(self.total_seconds(), 3),
            "steps_s": {n: round(s, 3) for n, s in self.steps},
        }
