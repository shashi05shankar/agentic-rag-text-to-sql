"""
Purpose:        Guardrails for rate limits and quota exhaustion against Groq/Gemini.
Responsibilities:
    - A thread-safe request-pacing limiter (requests/minute).
    - Classifiers that recognize transient rate-limit vs hard daily-quota errors
      from provider exceptions, so callers can retry vs fail-fast appropriately.
Dependencies:   stdlib only (threading, time).
Future extensions: exponential-backoff retry decorator; per-provider limiter registry;
    refine the classifiers once real Groq/Gemini error payloads are observed.
"""
from __future__ import annotations

import threading
import time


class RateLimiter:
    """Spaces calls so no more than `rpm` occur per minute, process-wide.

    A monotonic "next allowed" cursor is advanced under a lock; `acquire()` sleeps
    the caller until its slot. `rpm <= 0` disables pacing (returns immediately).
    """

    def __init__(self, rpm: int) -> None:
        self._min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> float:
        """Block until a slot is available; return the seconds actually waited."""
        if self._min_interval <= 0.0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self._min_interval
        if wait > 0.0:
            time.sleep(wait)
        return wait


# Substrings seen in provider errors. Deliberately broad; tighten against real payloads.
_RATE_LIMIT_MARKERS = ("rate limit", "ratelimit", "429", "too many requests", "quota")
_DAILY_QUOTA_MARKERS = ("per day", "daily", "rpd", "requests per day", "resource_exhausted")


def is_rate_limit_error(exc: BaseException) -> bool:
    """True if `exc` looks like a transient rate-limit (worth retrying/backing off)."""
    text = str(exc).lower()
    return any(marker in text for marker in _RATE_LIMIT_MARKERS)


def is_daily_quota_error(exc: BaseException) -> bool:
    """True if `exc` looks like a hard daily-quota exhaustion (fail fast, don't retry)."""
    text = str(exc).lower()
    return any(marker in text for marker in _DAILY_QUOTA_MARKERS)
