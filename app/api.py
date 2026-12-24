"""HTTP API. Run with: uvicorn app.api:app --reload

Every endpoint except /health, /ask and /auth/login needs `Authorization: Bearer <token>`
from /auth/login. The customer id and the role come from that session, never from the
request, and are checked here, in the backend: the web UI hiding a button is not a
permission. Customers get /chat and /me/*; the admin gets /admin/*.

The browser never calls this API directly: the Next.js server (frontend/) keeps the
token in an httpOnly cookie and forwards requests.
"""

import json
import logging
import queue
import threading
from collections.abc import Iterator
from typing import Literal

import httpx
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app import admin, auth, metrics
from app.agent.loop import Agent, AgentReply
from app.agent.memory import ConversationNotFound, UnknownCustomer
from app.config import Settings, get_settings
from app.db import connect
from app.rag.answer import RagService
from app.services import get_agent, get_rag_service
from app.store.account import my_requests, save_feedback
from app.store.approvals import DecisionError, decide_refund, list_refunds
from app.tools.handlers import get_order
from app.tools.schemas import GetOrderInput, SessionContext, ToolError

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("shopeasy.api")

app = FastAPI(title="ShopEasy Support Agent")
MODEL_DOWN = "Model server unreachable. Using Ollama? Check that `ollama serve` is running."


@app.exception_handler(httpx.ConnectError)
def model_server_unreachable(request: Request, exc: httpx.ConnectError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": MODEL_DOWN})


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


# ---- sessions ----

def get_db(settings: Settings = Depends(get_settings)) -> Iterator[psycopg.Connection]:
    with connect(settings.database_url) as conn:
        yield conn


def bearer_token(authorization: str = Header("")) -> str:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Not logged in.")
    return token


def current_user(token: str = Depends(bearer_token), conn=Depends(get_db)) -> auth.User:
    user = auth.user_for_token(conn, token)
    if user is None:
        raise HTTPException(status_code=401, detail="Your session has expired. Please log in again.")
    return user


def customer_user(user: auth.User = Depends(current_user)) -> auth.User:
    if user.role != "customer":
        raise HTTPException(status_code=403, detail="Only customers can do this.")
    return user


def admin_user(user: auth.User = Depends(current_user)) -> auth.User:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admins only.")
    return user


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=1, max_length=200)


@app.post("/auth/login")
def login(req: LoginRequest, conn=Depends(get_db), settings: Settings = Depends(get_settings)) -> dict:
    result = auth.login(conn, req.email, req.password, settings.session_ttl_hours)
    if result is None:
        raise HTTPException(status_code=401, detail="Wrong email or password.")
    token, user = result
    return {"token": token, "user": vars(user)}


@app.post("/auth/logout", status_code=204)
def logout(token: str = Depends(bearer_token), conn=Depends(get_db)) -> Response:
    auth.logout(conn, token)
    return Response(status_code=204)


@app.get("/auth/me")
def me(user: auth.User = Depends(current_user)) -> dict:
    return vars(user)


# ---- customer chat ----

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None


CARD_TYPES = {"get_order": "order", "create_ticket": "ticket", "request_refund": "refund"}


def reply_payload(reply: AgentReply) -> dict:
    """What the chat page shows: the reply, its sources (with their text, for the citation
    drawer), cards built from successful tool results, and the route and usage."""
    sources = {c.id: c for c in reply.retrieved}
    return {
        "conversation_id": reply.conversation_id,
        "message_id": reply.message_id,
        "reply": reply.text,
        "outcome": reply.outcome,
        "classification": reply.classification,
        "citations": [{**vars(c), "text": sources[c.chunk_id].content if c.chunk_id in sources else ""}
                      for c in reply.citations],
        "cards": [{"type": CARD_TYPES[t["name"]], **t["content"]} for t in reply.tool_calls
                  if t["ok"] and t["name"] in CARD_TYPES],
        "tool_calls": [{"name": t["name"], "ok": t["ok"]} for t in reply.tool_calls],
        "steps": reply.steps,
        "route": reply.route,
        "latency_ms": reply.latency_ms,
        "usage": metrics.totals(reply.llm_calls),
    }


def check_conversation(conn: psycopg.Connection, user: auth.User, conversation_id: str | None) -> None:
    if conversation_id is None:
        return
    row = conn.execute("SELECT customer_id FROM conversations WHERE id = %s", (conversation_id,)).fetchone()
    if row is None or row[0] != user.customer_id:  # someone else's looks the same as missing
        raise HTTPException(status_code=404, detail="Conversation not found.")


@app.post("/chat")
def chat(req: ChatRequest, user: auth.User = Depends(customer_user), conn=Depends(get_db),
         agent: Agent = Depends(get_agent)) -> dict:
    check_conversation(conn, user, req.conversation_id)
    try:
        reply = agent.respond(SessionContext(user.customer_id), req.message.strip(), req.conversation_id)
    except UnknownCustomer:
        raise HTTPException(status_code=401, detail="Unknown customer.") from None
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail="Conversation not found.") from None
    return reply_payload(reply)


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, user: auth.User = Depends(customer_user), conn=Depends(get_db),
                agent: Agent = Depends(get_agent)) -> StreamingResponse:
    """Server-sent events: status, step and delta events while the agent works (see
    app/agent/loop.py), then one `done` event with the checked reply, or one `error`."""
    check_conversation(conn, user, req.conversation_id)
    events: queue.Queue = queue.Queue()

    def run() -> None:
        try:
            reply = agent.respond(SessionContext(user.customer_id), req.message.strip(), req.conversation_id,
                                  on_event=events.put)
            events.put({"type": "done", **reply_payload(reply)})
        except ConversationNotFound:
            events.put({"type": "error", "status": 404, "detail": "Conversation not found."})
        except httpx.ConnectError:
            events.put({"type": "error", "status": 503, "detail": MODEL_DOWN})
        except Exception:
            log.exception("chat stream failed")
            events.put({"type": "error", "status": 500, "detail": "Something went wrong. Please try again."})
        finally:
            events.put(None)

    # The agent runs in its own thread so events reach the browser while it works. If the
    # browser disconnects, the agent still finishes and saves the conversation.
    threading.Thread(target=run, daemon=True).start()

    def stream() -> Iterator[str]:
        while (event := events.get()) is not None:
            yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/me/requests")
def requests_of_customer(user: auth.User = Depends(customer_user), conn=Depends(get_db)) -> dict:
    return my_requests(conn, user.customer_id)


class FeedbackRequest(BaseModel):
    message_id: int
    rating: Literal[-1, 0, 1]  # 0 removes the vote


@app.post("/me/feedback")
def feedback(req: FeedbackRequest, user: auth.User = Depends(customer_user), conn=Depends(get_db)) -> dict:
    if not save_feedback(conn, user.customer_id, req.message_id, req.rating):
        raise HTTPException(status_code=404, detail="Message not found.")
    return {"message_id": req.message_id, "rating": req.rating}


# ---- admin ----

class DecisionRequest(BaseModel):
    approve: bool


@app.get("/admin/refunds")
def admin_refunds(status: Literal["pending_approval", "approved", "rejected", ""] = "pending_approval",
                  _: auth.User = Depends(admin_user), conn=Depends(get_db)) -> list[dict]:
    refunds = list_refunds(conn, status or None)
    for r in refunds:
        try:
            r["order"] = get_order(conn, SessionContext(r["customer_id"]), GetOrderInput(order_id=r["order_id"]))
        except ToolError:
            r["order"] = None
    return refunds


@app.post("/admin/refunds/{refund_id}/decision")
def admin_decide(refund_id: int, req: DecisionRequest, user: auth.User = Depends(admin_user),
                 conn=Depends(get_db)) -> dict:
    try:  # the reviewer is the logged-in admin, not a name typed into a form
        status = decide_refund(conn, refund_id, req.approve, user.name)
    except DecisionError as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    return {"id": refund_id, "status": status, "decided_by": user.name}


Topic = Literal["order", "shipping", "returns", "billing", "product", "account", "other"]


@app.get("/admin/tickets")
def admin_tickets(topic: Topic | None = None, urgency: Literal["low", "medium", "high"] | None = None,
                  status: Literal["open", "closed"] | None = None,
                  _: auth.User = Depends(admin_user), conn=Depends(get_db)) -> list[dict]:
    return admin.list_tickets(conn, topic, urgency, status)


@app.get("/admin/conversations")
def admin_conversations(_: auth.User = Depends(admin_user), conn=Depends(get_db)) -> list[dict]:
    return admin.list_conversations(conn)


@app.get("/admin/conversations/{conversation_id}")
def admin_conversation(conversation_id: str, _: auth.User = Depends(admin_user), conn=Depends(get_db)) -> dict:
    detail = admin.conversation_detail(conn, conversation_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return detail


@app.get("/admin/metrics")
def admin_metrics(hours: int = Query(24, ge=1, le=24 * 90), _: auth.User = Depends(admin_user),
                  conn=Depends(get_db)) -> dict:
    return metrics.summary(conn, hours)


@app.get("/admin/evals")
def admin_evals(_: auth.User = Depends(admin_user), settings: Settings = Depends(get_settings)) -> list[dict]:
    return admin.list_eval_runs(settings.evals_results_dir)


@app.get("/admin/evals/{run}")
def admin_eval_run(run: str, _: auth.User = Depends(admin_user), settings: Settings = Depends(get_settings)) -> dict:
    detail = admin.eval_run(settings.evals_results_dir, run)
    if detail is None:
        raise HTTPException(status_code=404, detail="Eval run not found.")
    return detail
