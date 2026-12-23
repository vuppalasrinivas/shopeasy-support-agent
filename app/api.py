"""HTTP API. Run with: uvicorn app.api:app --reload

Authentication is out of scope for this demo: the X-Customer-Id header stands in for the
customer id a real login session would provide. Everything after that point (tool
ownership checks, conversation ownership) is enforced in code.
"""

import logging

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.agent.loop import Agent
from app.agent.memory import ConversationNotFound, UnknownCustomer
from app.rag.answer import RagService
from app.services import get_agent, get_rag_service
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
    )
