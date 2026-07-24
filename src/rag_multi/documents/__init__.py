"""Uploaded-document session management (Phase 1).

Ingests uploaded files into a preserved representation + per-document vector index,
and keeps them available for the lifetime of the server process ("session").
"""

from rag_multi.documents.ingest import ingest_file
from rag_multi.documents.store import DocumentStore, StoredDocument

__all__ = ["ingest_file", "DocumentStore", "StoredDocument"]
