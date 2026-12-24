import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent.loop import AgentReply
from app.agent.memory import ConversationNotFound, UnknownCustomer
from app.api import app, get_db
from app.config import get_settings
from app.rag.answer import Answer, Citation
from app.rag.retrieve import RetrievedChunk
from app.services import get_agent, get_rag_service
from app.tools.registry import run_tool
from app.tools.schemas import SessionContext
from tests.conftest import NOW


class StubRag:
    def __init__(self):
        self.questions = []

    def ask(self, question):
        self.questions.append(question)
        chunk = RetrievedChunk("refunds#exceptions", "Refund Policy", "Exceptions", "...", 0.712345)
        return Answer("15 days. [1]", "answered",
                      [Citation(1, chunk.id, chunk.title)], [chunk])


def client_with(stub):
    app.dependency_overrides[get_rag_service] = lambda: stub
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_ask_returns_answer_citations_and_retrieval():
    stub = StubRag()
    resp = client_with(stub).post("/ask", json={"question": "  headphones?  "})

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "15 days. [1]"
    assert body["outcome"] == "answered"
    assert body["citations"][0]["chunk_id"] == "refunds#exceptions"
    assert body["retrieved"] == [
        {"chunk_id": "refunds#exceptions", "title": "Refund Policy - Exceptions", "similarity": 0.7123}]
    assert stub.questions == ["headphones?"]


def test_empty_and_oversized_questions_are_rejected():
    client = client_with(StubRag())
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 2001}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_unreachable_model_server_returns_503():
    class DownRag:
        def ask(self, question):
            raise httpx.ConnectError("Connection refused")

    resp = client_with(DownRag()).post("/ask", json={"question": "hi"})
    assert resp.status_code == 503
    assert "ollama serve" in resp.json()["detail"]


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


# ---- /chat ----

class StubAgent:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def respond(self, ctx, message, conversation_id=None):
        self.calls.append((ctx.customer_id, message, conversation_id))
        if self.error:
            raise self.error
        return AgentReply("Delivered.", "answered", "conv-1", {"topic": "order", "urgency": "low", "valid": True},
                          tool_calls=[{"name": "get_order", "input": {}, "ok": True, "content": {}}], steps=2)


def chat_client(agent):
    app.dependency_overrides[get_agent] = lambda: agent
    return TestClient(app)


def test_chat_uses_the_session_customer():
    agent = StubAgent()
    resp = chat_client(agent).post("/chat", json={"message": " where is my order? "},
                                   headers={"X-Customer-Id": "CUST-001"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["conversation_id"] == "conv-1" and body["reply"] == "Delivered."
    assert body["tool_calls"] == [{"name": "get_order", "ok": True}]
    assert agent.calls == [("CUST-001", "where is my order?", None)]


def test_chat_requires_a_customer_header():
    assert chat_client(StubAgent()).post("/chat", json={"message": "hi"}).status_code == 422


@pytest.mark.parametrize("error,status", [(UnknownCustomer("x"), 401), (ConversationNotFound("x"), 404)])
def test_chat_errors(error, status):
    resp = chat_client(StubAgent(error)).post("/chat", json={"message": "hi", "conversation_id": "c"},
                                              headers={"X-Customer-Id": "CUST-001"})
    assert resp.status_code == status


def test_chat_returns_route_latency_and_usage():
    class RoutedAgent(StubAgent):
        def respond(self, ctx, message, conversation_id=None):
            reply = super().respond(ctx, message, conversation_id)
            reply.route = {"tier": "small", "model": "m", "reason": "r"}
            reply.latency_ms = 1234
            reply.llm_calls = [{"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.0}]
            return reply

    body = chat_client(RoutedAgent()).post("/chat", json={"message": "hi"},
                                           headers={"X-Customer-Id": "CUST-001"}).json()
    assert body["route"]["tier"] == "small" and body["latency_ms"] == 1234
    assert body["usage"] == {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.0}


# ---- admin (Phase 5) ----

ADMIN = {"X-Admin-Token": "secret"}


@pytest.fixture
def admin_client(store, settings):
    run_tool(store, SessionContext("CUST-001"), "request_refund",
             {"order_id": "ORD-10001", "reason": "Stopped working."}, now=NOW)
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(update={"admin_token": "secret"})
    app.dependency_overrides[get_db] = lambda: store
    return TestClient(app)


def test_admin_needs_the_token(admin_client, settings):
    assert admin_client.get("/admin/refunds").status_code == 401
    assert admin_client.get("/admin/refunds", headers={"X-Admin-Token": "wrong"}).status_code == 401
    app.dependency_overrides[get_settings] = lambda: settings  # no ADMIN_TOKEN set
    assert admin_client.get("/admin/refunds", headers=ADMIN).status_code == 503


def test_admin_approves_a_refund_once(admin_client):
    pending = admin_client.get("/admin/refunds", headers=ADMIN).json()
    assert [(r["order_id"], r["status"], r["amount"]) for r in pending] == [("ORD-10001", "pending_approval", "79.99")]
    rid = pending[0]["id"]

    blank = admin_client.post(f"/admin/refunds/{rid}/decision", json={"approve": True, "reviewer": "  "}, headers=ADMIN)
    assert blank.status_code == 422
    ok = admin_client.post(f"/admin/refunds/{rid}/decision", json={"approve": True, "reviewer": " Sam "}, headers=ADMIN)
    assert ok.json() == {"id": rid, "status": "approved", "decided_by": "Sam"}
    again = admin_client.post(f"/admin/refunds/{rid}/decision", json={"approve": False, "reviewer": "Sam"}, headers=ADMIN)
    assert again.status_code == 409
    assert admin_client.get("/admin/refunds", headers=ADMIN).json() == []
    assert admin_client.get("/admin/refunds", params={"status": ""}, headers=ADMIN).json()[0]["status"] == "approved"


def test_admin_metrics(admin_client, store):
    store.execute("TRUNCATE request_log CASCADE")
    body = admin_client.get("/admin/metrics", params={"hours": 1}, headers=ADMIN).json()
    assert body["requests"] == 0 and body["error_rate"] is None
    assert admin_client.get("/admin/metrics", params={"hours": 0}, headers=ADMIN).status_code == 422
