import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent.loop import AgentReply
from app.agent.memory import ConversationNotFound, UnknownCustomer
from app.api import app
from app.rag.answer import Answer, Citation
from app.rag.retrieve import RetrievedChunk
from app.services import get_agent, get_rag_service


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
