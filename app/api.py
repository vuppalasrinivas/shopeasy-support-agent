"""HTTP API. Run with: uvicorn app.api:app --reload"""

import logging

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.rag.answer import RagService
from app.services import get_rag_service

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
