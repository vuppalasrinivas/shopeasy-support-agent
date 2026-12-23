import httpx
from fastapi.testclient import TestClient

from app.api import app
from app.rag.answer import Answer, Citation
from app.rag.retrieve import RetrievedChunk
from app.services import get_rag_service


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
