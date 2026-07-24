"""Resilience seam: pacing math and error classification."""
from __future__ import annotations

import time

from rag_multi.core.resilience import (
    RateLimiter,
    is_daily_quota_error,
    is_rate_limit_error,
)


def test_rate_limiter_disabled_when_rpm_zero() -> None:
    limiter = RateLimiter(rpm=0)
    assert limiter.acquire() == 0.0


def test_rate_limiter_paces_second_call() -> None:
    limiter = RateLimiter(rpm=120)  # 0.5s spacing
    assert limiter.acquire() == 0.0  # first call is immediate
    start = time.monotonic()
    waited = limiter.acquire()       # second call must wait ~0.5s
    elapsed = time.monotonic() - start
    assert waited > 0.0
    assert elapsed >= 0.4


def test_rate_limit_error_classifier() -> None:
    assert is_rate_limit_error(Exception("Error 429: Too Many Requests"))
    assert is_rate_limit_error(Exception("rate limit exceeded"))
    assert not is_rate_limit_error(Exception("connection reset"))


def test_daily_quota_error_classifier() -> None:
    assert is_daily_quota_error(Exception("quota exceeded: 1000 requests per day"))
    assert is_daily_quota_error(Exception("RESOURCE_EXHAUSTED"))
    assert not is_daily_quota_error(Exception("transient 429 rate limit"))
