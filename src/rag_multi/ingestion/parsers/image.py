"""
Purpose:        Image parser -> UnifiedDocument (Gemini transcription + best-effort structured).
Dependencies:   parsers.{base, vision_ocr, structured}.
"""
from __future__ import annotations

from pathlib import Path

from rag_multi.ingestion.parsers.base import (
    DocumentSegment,
    ParseContext,
    UnifiedDocument,
)
from rag_multi.ingestion.parsers.structured import best_effort_structured
from rag_multi.ingestion.parsers.vision_ocr import transcribe_image


class ImageParser:
    name = "image"
    file_type = "image"
    extensions = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

    def parse(self, path: Path, *, context: ParseContext) -> UnifiedDocument:
        if context.vision_model is None:
            raise ValueError("image parsing requires a vision model")
        text = transcribe_image(path, vision_model=context.vision_model)
        segments = [DocumentSegment(ordinal=1, text=text, kind="page")]
        structured = best_effort_structured(path, "image", context.extractor)
        return UnifiedDocument(
            file_type=self.file_type, segments=segments, structured=structured,
        )
