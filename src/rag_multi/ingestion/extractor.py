"""
Purpose:        Vision extraction of structured fields from a document image (Groq Scout).
Responsibilities:
    - Encode a PNG as a data URL and prompt a multimodal model for `ExtractedDocument`.
    - Bind the model to structured output so the result is a validated Pydantic object.
    - Stay testable offline: the caller may inject any object exposing `.invoke()`
      (a stubbed extractor), so no key/network is needed in tests.
Dependencies:   langchain-core messages; core.llm (ChatGroq, lazy). PNG via stdlib base64.
Future extensions: Docling-text cross-check + reconciliation; few-shot exemplars;
    multi-image (multi-page) statements.
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage

from rag_multi.core.vision import build_vision_model
from rag_multi.ingestion.schema import ExtractedDocument

_SYSTEM_PROMPT = (
    "You are a precise financial-document extraction engine. You are shown an image of a "
    "single financial document (a credit-card statement, an invoice, or a receipt). "
    "Extract the requested fields exactly as printed. Amounts are numbers without currency "
    "symbols; credits, refunds, and payments are negative. Return only the structured schema."
)

_USER_PROMPT = (
    "Extract this document. Identify its type; the primary entity (issuing bank for a "
    "statement, the merchant/vendor for an invoice or receipt); the document date; the "
    "grand total (a statement's *new balance*, or an invoice/receipt total); the currency; "
    "and every line item or transaction with its description and signed amount."
)


class SupportsInvoke(Protocol):
    def invoke(self, input: Any) -> Any:  # pragma: no cover - protocol
        ...


def _encode_png(path: Path) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_extractor(*, model: Any | None = None) -> SupportsInvoke:
    """Return a structured extractor: a runnable whose `.invoke()` yields `ExtractedDocument`.

    Builds a Gemini vision model bound to structured output unless one is injected.
    """
    model = model or build_vision_model()
    return model.with_structured_output(ExtractedDocument)


def extract_from_image(
    image_path: Path,
    *,
    extractor: SupportsInvoke | None = None,
) -> ExtractedDocument:
    """Extract structured fields from a document PNG.

    `extractor` may be injected (e.g. a stub in tests, or a prebuilt structured model);
    otherwise a Groq Scout extractor is built (requires GROQ_API_KEY).
    """
    extractor = extractor or build_extractor()
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=[
            {"type": "text", "text": _USER_PROMPT},
            {"type": "image_url", "image_url": {"url": _encode_png(Path(image_path))}},
        ]),
    ]
    result = extractor.invoke(messages)
    if not isinstance(result, ExtractedDocument):
        # Structured-output models return the schema type; be defensive about dict returns.
        result = ExtractedDocument.model_validate(result)
    return result
