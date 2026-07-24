"""
Purpose:        Request/response models for the HTTP API.
Dependencies:   pydantic; ingestion.schema, agents.state (reused as response bodies).
"""
from __future__ import annotations

from datetime import date, datetime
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


class UploadSummary(BaseModel):
    """Library entry for an ingested document."""

    doc_id: str
    filename: str
    file_type: str
    page_count: int
    chunk_count: int
    has_structured: bool
    created_at: datetime


class AskRequest(BaseModel):
    question: str
    session_id: str | None = None   # stable id -> continuing conversation memory


class MultiAskRequest(BaseModel):
    question: str
    doc_ids: list[str] | None = None   # None -> all documents; else the selected subset
    session_id: str | None = None
