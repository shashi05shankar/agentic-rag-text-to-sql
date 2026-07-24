"""
Purpose:        Vision transcription helpers (image / scanned-PDF -> full Markdown text).
Dependencies:   Pillow (image normalization), langchain-core messages; a vision model
    is injected by the caller (never built here).
Future extensions: language hints; table-structure preservation.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

_TRANSCRIBE_SYSTEM = (
    "You are a precise document-transcription engine. Transcribe the document image to "
    "clean Markdown. Preserve ALL text verbatim: field labels and their values (e.g. "
    "Invoice Number, Order ID, GST Number, PAN, Billing Address, Shipping Address, dates, "
    "totals), every table (as a Markdown table), headings, and line items. Do not summarize "
    "or omit anything. Output only the transcription."
)


def png_data_url(path: Path) -> str:
    """Return a base64 PNG data URL, converting non-PNG images as needed."""
    if path.suffix.lower() == ".png":
        raw = path.read_bytes()
    else:
        from PIL import Image

        buf = io.BytesIO()
        Image.open(path).convert("RGB").save(buf, "PNG")
        raw = buf.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def transcribe_data_url(data_url: str, *, vision_model: Any) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage

    result = vision_model.invoke([
        SystemMessage(content=_TRANSCRIBE_SYSTEM),
        HumanMessage(content=[
            {"type": "text", "text": "Transcribe this document image."},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]),
    ])
    content = result.content
    return content if isinstance(content, str) else str(content)


def transcribe_image(path: Path, *, vision_model: Any) -> str:
    """Transcribe an image document to full Markdown text via the vision model."""
    return transcribe_data_url(png_data_url(path), vision_model=vision_model)
