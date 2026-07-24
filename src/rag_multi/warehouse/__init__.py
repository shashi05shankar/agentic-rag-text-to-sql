"""Structured warehouse (Phase 2): DuckDB in dev, Postgres seam for prod.

Stores canonical document + line-item records so the agent can look up prior charges
and cross-reference history when explaining a charge.
"""

from rag_multi.warehouse.store import (
    Warehouse,
    connect,
    default_warehouse_path,
)

__all__ = ["Warehouse", "connect", "default_warehouse_path"]
