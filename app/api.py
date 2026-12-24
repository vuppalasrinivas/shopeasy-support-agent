"""HTTP API. Run with: uvicorn app.api:app --reload

Authentication is out of scope for this demo: the X-Customer-Id header stands in for the
customer id a real login session would provide. Everything after that point (tool
ownership checks, conversation ownership) is enforced in code.

Admin endpoints (refund decisions, metrics) need the X-Admin-Token header to match
ADMIN_TOKEN. The agent has no route to them.
"""

import logging
import secrets
from collections.abc import Iterator
from typing import Annotated

import httpx
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints

from app import metrics
from app.agent.loop import Agent
from app.agent.memory import ConversationNotFound, UnknownCustomer
from app.config import Settings, get_settings
from app.db import connect
from app.rag.answer import RagService
from app.services import get_agent, get_rag_service
from app.store.approvals import DecisionError, decide_refund, list_refunds
from app.tools.schemas import SessionContext

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="ShopEasy Support Agent")


@app.exception_handler(httpx.ConnectError)
def model_server_unreachable(request: Request, exc: httpx.ConnectError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "Model server unreachable. Using Ollama? Check that `ollama serve` is running."},
    )


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class CitationOut(BaseModel):
    number: int
    chunk_id: str
    title: str


class RetrievedOut(BaseModel):
    chunk_id: str
    title: str
    similarity: float


class AskResponse(BaseModel):
    answer: str
    outcome: str
    citations: list[CitationOut]
    retrieved: list[RetrievedOut]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest, rag: RagService = Depends(get_rag_service)) -> AskResponse:
    result = rag.ask(req.question.strip())
    return AskResponse(
        answer=result.text,
        outcome=result.outcome,
        citations=[CitationOut(**vars(c)) for c in result.citations],
        retrieved=[
            RetrievedOut(chunk_id=c.id, title=c.title, similarity=round(c.similarity, 4))
            for c in result.retrieved
        ],
    )


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None


class ToolCallOut(BaseModel):
    name: str
    ok: bool


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    outcome: str
    classification: dict
    citations: list[CitationOut]
    tool_calls: list[ToolCallOut]
    steps: int
    route: dict  # {"tier", "model", "reason"}
    latency_ms: int
    usage: dict  # {"input_tokens", "output_tokens", "cost_usd"}


@app.post("/chat")
def chat(req: ChatRequest, x_customer_id: str = Header(min_length=1),
         agent: Agent = Depends(get_agent)) -> ChatResponse:
    try:
        reply = agent.respond(SessionContext(x_customer_id), req.message.strip(), req.conversation_id)
    except UnknownCustomer:
        raise HTTPException(status_code=401, detail="Unknown customer.") from None
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail="Conversation not found.") from None
    return ChatResponse(
        conversation_id=reply.conversation_id,
        reply=reply.text,
        outcome=reply.outcome,
        classification=reply.classification,
        citations=[CitationOut(**vars(c)) for c in reply.citations],
        tool_calls=[ToolCallOut(name=t["name"], ok=t["ok"]) for t in reply.tool_calls],
        steps=reply.steps,
        route=reply.route,
        latency_ms=reply.latency_ms,
        usage=metrics.totals(reply.llm_calls),
    )


# ---- admin ----

def get_db(settings: Settings = Depends(get_settings)) -> Iterator[psycopg.Connection]:
    with connect(settings.database_url) as conn:
        yield conn


def require_admin(x_admin_token: str = Header(""), settings: Settings = Depends(get_settings)) -> None:
    if not settings.admin_token:
        raise HTTPException(status_code=503, detail="Admin API is off. Set ADMIN_TOKEN to turn it on.")
    if not secrets.compare_digest(x_admin_token.encode(), settings.admin_token.encode()):
        raise HTTPException(status_code=401, detail="Invalid admin token.")


class DecisionRequest(BaseModel):
    approve: bool
    reviewer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


@app.get("/admin/refunds", dependencies=[Depends(require_admin)])
def admin_refunds(status: str | None = Query("pending_approval"), conn=Depends(get_db)) -> list[dict]:
    return list_refunds(conn, status or None)


@app.post("/admin/refunds/{refund_id}/decision", dependencies=[Depends(require_admin)])
def admin_decide(refund_id: int, req: DecisionRequest, conn=Depends(get_db)) -> dict:
    try:
        status = decide_refund(conn, refund_id, req.approve, req.reviewer)
    except DecisionError as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    return {"id": refund_id, "status": status, "decided_by": req.reviewer}


@app.get("/admin/metrics", dependencies=[Depends(require_admin)])
def admin_metrics(hours: int = Query(24, ge=1, le=24 * 90), conn=Depends(get_db)) -> dict:
    return metrics.summary(conn, hours)
