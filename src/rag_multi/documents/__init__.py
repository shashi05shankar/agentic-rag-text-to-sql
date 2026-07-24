"""Uploaded-document session management.

Ingests uploaded files into a preserved representation + the shared corpus index, and
keeps them available for the lifetime of the server process ("session").
"""

from rag_multi.documents.ingest import ingest_file
from rag_multi.documents.store import DocumentStore

__all__ = ["ingest_file", "DocumentStore"]
