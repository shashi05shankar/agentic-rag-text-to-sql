"""
Purpose:        Chroma vector index over the policy corpus, using the Gemini embedding seam.
Responsibilities:
    - Build/open a Chroma collection (ephemeral for tests, persistent for dev).
    - Embed chunks with the injected/default embedder (google or fake) and add them.
    - Retrieve the top-k chunks for a query, returning citation-ready results.
Dependencies:   chromadb; core.embeddings; rag.chunking.
Future extensions: Qdrant backend for prod (same interface); metadata filtering by
    policy source; MMR / hybrid retrieval.

We embed explicitly and pass vectors to Chroma (rather than using Chroma's own embedding
function) so the embedding provider stays the single seam and tests run offline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel

from rag_multi.core.embeddings import build_embeddings
from rag_multi.rag.chunking import PolicyChunk

_COLLECTION = "policies"
_CHROMA_SETTINGS = ChromaSettings(anonymized_telemetry=False, allow_reset=True)


class RetrievedChunk(BaseModel):
    chunk_id: str
    source: str
    title: str
    heading: str
    text: str
    score: float     # cosine similarity in [-1, 1]; higher is closer

    def citation(self) -> str:
        """Compact provenance label, e.g. `late_payment_fee › Amount of the fee`."""
        return f"{self.source} › {self.heading}"


class PolicyIndex:
    """A Chroma-backed index of policy chunks."""

    def __init__(self, client: Any, collection: Any, embeddings: Any) -> None:
        self._client = client
        self._collection = collection
        self._embeddings = embeddings

    @classmethod
    def open(
        cls,
        *,
        persist_dir: str | Path | None = None,
        embeddings: Any | None = None,
        settings: Any | None = None,
        collection_name: str = _COLLECTION,
    ) -> "PolicyIndex":
        # Note: chromadb caches ephemeral clients by settings, so distinct in-memory
        # indexes must use distinct `collection_name`s (tests pass a unique name).
        if persist_dir is not None:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(persist_dir), settings=_CHROMA_SETTINGS)
        else:
            client = chromadb.EphemeralClient(settings=_CHROMA_SETTINGS)
        embeddings = embeddings or build_embeddings(settings=settings)
        collection = client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )
        return cls(client, collection, embeddings)

    def add(self, chunks: list[PolicyChunk]) -> int:
        """Embed and add chunks (idempotent by chunk_id via upsert)."""
        if not chunks:
            return 0
        vectors = self._embeddings.embed_documents([c.text for c in chunks])
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "title": c.title, "heading": c.heading}
                       for c in chunks],
        )
        return len(chunks)

    def retrieve(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        """Return the top-k most similar chunks; `[]` if the index is empty."""
        n = self.count()
        if n == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self._embeddings.embed_query(query)],
            n_results=min(k, n),
        )
        out: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        ):
            out.append(RetrievedChunk(
                chunk_id=cid, source=meta["source"], title=meta["title"],
                heading=meta["heading"], text=doc, score=1.0 - float(dist),
            ))
        return out

    def count(self) -> int:
        return self._collection.count()
