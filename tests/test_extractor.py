"""Vision extractor: image encoding + injected (offline) extractor path."""
from __future__ import annotations

from typing import Any

from rag_multi.ingestion.extractor import extract_from_image
from rag_multi.ingestion.schema import ExtractedDocument, ExtractedLine


class _StubExtractor:
    """Mimics a structured model: `.invoke(messages)` -> ExtractedDocument."""

    def __init__(self, result: ExtractedDocument) -> None:
        self.result = result
        self.seen_messages: Any = None

    def invoke(self, messages: Any) -> ExtractedDocument:
        self.seen_messages = messages
        return self.result


def test_extract_uses_injected_extractor_and_encodes_image(tmp_path) -> None:
    png = tmp_path / "doc.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfake-bytes")  # only needs to be readable

    canned = ExtractedDocument(
        doc_type="receipt", primary_entity="FreshCart Market",
        total="42.00", lines=[ExtractedLine(description="Bananas", amount="42.00")],
    )
    stub = _StubExtractor(canned)
    result = extract_from_image(png, extractor=stub)

    assert result is canned
    # The multimodal message must carry a base64 PNG data URL.
    human = stub.seen_messages[1]
    image_part = next(p for p in human.content if p["type"] == "image_url")
    assert image_part["image_url"]["url"].startswith("data:image/png;base64,")
