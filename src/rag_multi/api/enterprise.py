"""POST /api/v1/enterprise/ask — the router agent (document RAG + Text-to-SQL).

The agent is built lazily once per process (loads the embedder, the cross-encoder and the
database schema) and is overridable in tests via `app.dependency_overrides[get_enterprise_agent]`.
"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from rag_multi.core.llm import chat_model_available
from rag_multi.enterprise.agent import EnterpriseAgent, EnterpriseResponse

router = APIRouter(prefix="/enterprise", tags=["enterprise"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None      # reuse across turns for conversation memory


class AskResponse(EnterpriseResponse):
    thread_id: str


def get_enterprise_agent(request: Request) -> EnterpriseAgent:
    state = request.app.state
    if getattr(state, "enterprise_agent", None) is None:
        if not chat_model_available():
            raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured.")
        with state.retriever_lock:
            if getattr(state, "enterprise_agent", None) is None:
                from rag_multi.enterprise.build import build_enterprise_agent
                try:
                    state.enterprise_agent = build_enterprise_agent(checkpointer=state.checkpointer)
                except Exception as exc:  # noqa: BLE001 - surface config problems as 503, not 500
                    raise HTTPException(status_code=503, detail=f"Enterprise agent unavailable: {exc}") from exc
    return state.enterprise_agent


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, agent: EnterpriseAgent = Depends(get_enterprise_agent)) -> AskResponse:
    thread_id = req.thread_id or f"ent:{uuid.uuid4().hex[:12]}"
    result = agent.ask(req.question, thread_id=thread_id)
    return AskResponse(**result.model_dump(), thread_id=thread_id)
