"""
Purpose:        Request/response models for the HTTP API.
Dependencies:   pydantic; ingestion.schema, agents.state (reused as response bodies).
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel

from rag_multi.ingestion.schema import ExtractedDocument


class DocumentSummary(BaseModel):
    doc_id: str
    doc_type: str
    primary_entity: str
    document_date: date
    total: Decimal
    currency: str
    line_count: int


class ExplainRequest(BaseModel):
    doc_id: str
    question: str


class ExplainUploadedRequest(BaseModel):
    """Ask about an ad-hoc, just-uploaded document (not in the catalog)."""

    document: ExtractedDocument
    question: str


class HealthResponse(BaseModel):
    status: str
    documents: int
    chat_model_available: bool
    embeddings_available: bool
