"""
Purpose:        Heading-aware chunking of the markdown policy corpus.
Responsibilities:
    - Split each policy doc into section chunks at `##` headings, preserving the
      document title and section heading as metadata for citations.
    - Load all policy documents from the knowledge directory.
Dependencies:   pydantic (stdlib pathlib). No ML — deterministic and offline.
Future extensions: sub-split overly long sections with token-aware windows;
    support `###` sub-sections; sentence-window retrieval.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from rag_multi.core.config import PROJECT_ROOT

DEFAULT_POLICY_DIR: Path = PROJECT_ROOT / "knowledge" / "policies"

# A section body shorter than this (excluding its heading) is treated as a title/intro
# stub and dropped, so we don't index near-empty chunks.
_MIN_BODY_CHARS = 20


class PolicyChunk(BaseModel):
    chunk_id: str
    source: str      # file stem, e.g. "late_payment_fee"
    title: str       # document H1
    heading: str     # section H2 (or the title for the intro section)
    text: str        # heading + body, as indexed/cited


def chunk_markdown(markdown: str, source: str) -> list[PolicyChunk]:
    """Split one markdown document into section chunks at `##` boundaries."""
    lines = markdown.splitlines()
    title = source
    for ln in lines:
        if ln.startswith("# ") and not ln.startswith("## "):
            title = ln[2:].strip()
            break

    sections: list[tuple[str, list[str]]] = []
    heading = title
    body: list[str] = []
    for ln in lines:
        if ln.startswith("## "):
            sections.append((heading, body))
            heading, body = ln[3:].strip(), []
        elif not (ln.startswith("# ") and not ln.startswith("## ")):
            body.append(ln)  # keep everything except the H1 title line
    sections.append((heading, body))

    chunks: list[PolicyChunk] = []
    for heading, body in sections:
        # Drop the pre-`##` intro section: it is just the title + boilerplate
        # attribution, identical across documents and worthless to retrieve.
        if heading == title:
            continue
        body_text = "\n".join(body).strip()
        if len(body_text) < _MIN_BODY_CHARS:
            continue
        chunks.append(PolicyChunk(
            chunk_id=f"{source}::{len(chunks)}", source=source,
            title=title, heading=heading, text=f"## {heading}\n{body_text}".strip(),
        ))
    return chunks


def load_policy_chunks(policy_dir: Path | None = None) -> list[PolicyChunk]:
    """Load and chunk every `*.md` policy document in the knowledge directory."""
    policy_dir = policy_dir or DEFAULT_POLICY_DIR
    chunks: list[PolicyChunk] = []
    for path in sorted(policy_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), source=path.stem))
    return chunks
