"""
Purpose:        Consistent, single-configuration logging for library + scripts.
Responsibilities:
    - Configure the root logger once (idempotent), honoring the configured level.
    - Hand out named child loggers to modules.
Dependencies:   stdlib logging only.
Future extensions: JSON formatter for structured log shipping; per-run correlation ids.
"""
from __future__ import annotations

import logging
import os

_CONFIGURED = False
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(level: str | int | None = None) -> None:
    """Configure the root logger exactly once. Level resolves from the argument,
    then RAG_MULTI_LOG_LEVEL, then INFO."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    resolved = level or os.getenv("RAG_MULTI_LOG_LEVEL", "INFO")
    logging.basicConfig(level=resolved, format=_DEFAULT_FORMAT)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a named logger, configuring logging on first use."""
    configure_logging()
    return logging.getLogger(name)
