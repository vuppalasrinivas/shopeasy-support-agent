"""The main flow end to end, through the HTTP API, with the real agent, tools, memory,
metrics and database. Only the model is replaced by tests/scripted.py, so the flow is
the same on every run.

Customer asks for a refund -> it waits for approval -> the admin sees it with the order
and the conversation, and approves it -> the customer sees the new status.
"""

import json

import pytest
from fastapi.testclient import TestClient

from app.agent.loop import Agent
from app.api import app, get_db
from app.auth import seed_users
from app.config import get_settings
from app.db import connect
from app.metrics import MeteredLLM
from app.rag.retrieve import RetrievedChunk
from app.services import get_agent
from tests.conftest import NOW, TEST_DATABASE_URL, FakeEmbedder
from tests.scripted import RuleBasedLLM


@pytest.fixture
def client(store, settings):
    seed_users(store, settings)
    store.execute("TRUNCATE request_log CASCADE")
    agent = Agent(settings, FakeEmbedder(), MeteredLLM(RuleBasedLLM("scripted-large"), "large", {}),
                  lambda: connect(TEST_DATABASE_URL), small_llm=MeteredLLM(RuleBasedLLM("scripted-small"), "small", {}))
    agent.retrieve = lambda conn, query, vec, k: [RetrievedChunk(
        "refunds#eligibility", "Refund Policy", "Eligibility",
        "Refund Policy - Eligibility\n\nMost items can be refunded within 30 days of delivery.", 0.7)]
    agent.clock = lambda: NOW
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = lambda: store
    app.dependency_overrides[get_agent] = lambda: agent
    yield TestClient(app)
    app.dependency_overrides.clear()


def login(client, email, password):
    token = client.post("/auth/login", json={"email": email, "password": password}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def stream(client, headers, message, conversation_id=None) -> list[dict]:
    resp = client.post("/chat/stream", json={"message": message, "conversation_id": conversation_id},
                       headers=headers)
    assert resp.status_code == 200
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_refund_request_approval_and_status_update(client):
    alice = login(client, "alice@example.com", "demo-customer")
    bob = login(client, "bob@example.com", "demo-customer")
    admin = login(client, "admin@shopeasy.test", "demo-admin")

    # 1. Alice asks for a refund in the chat. The reply streams, then ends with a refund card.
    events = stream(client, alice, "I'd like a refund for ORD-10001, the headphones stopped working.")
    assert "Submitting your refund request" in [e.get("text") for e in events if e["type"] == "status"]
    assert any(e["type"] == "delta" for e in events)
    done = events[-1]
    assert done["type"] == "done" and done["outcome"] == "answered"
    assert done["cards"][0]["type"] == "refund" and done["cards"][0]["status"] == "pending_approval"
    assert "review" in done["reply"] and "approved" not in done["reply"].lower()

    # 2. Her requests panel shows it waiting for approval. Bob sees nothing of it.
    [refund] = client.get("/me/requests", headers=alice).json()["refunds"]
    assert (refund["order_id"], refund["status"]) == ("ORD-10001", "pending_approval")
    assert client.get("/me/requests", headers=bob).json()["refunds"] == []
    assert client.get("/admin/refunds", headers=bob).status_code == 403

    # 3. The admin sees it with the order and can open the conversation, step by step.
    [pending] = client.get("/admin/refunds", headers=admin).json()
    assert pending["order"]["status"] == "delivered"
    assert pending["conversation_id"] == done["conversation_id"]
    detail = client.get(f"/admin/conversations/{pending['conversation_id']}", headers=admin).json()
    steps = detail["turns"][0]["steps"]
    assert [s["kind"] for s in steps] == ["classify", "retrieve", "route", "llm", "tool", "llm"]
    assert steps[4]["name"] == "request_refund" and steps[4]["ok"]
    assert steps[3]["call"]["model"] == "scripted-large"  # an order question goes to the large model

    # 4. The admin approves it; the decision is recorded under the admin's name.
    decision = client.post(f"/admin/refunds/{pending['id']}/decision", json={"approve": True}, headers=admin)
    assert decision.json()["status"] == "approved"

    # 5. Alice sees the new status, and can rate the reply.
    [refund] = client.get("/me/requests", headers=alice).json()["refunds"]
    assert refund["status"] == "approved" and refund["decided_at"]
    assert client.post("/me/feedback", json={"message_id": done["message_id"], "rating": 1},
                       headers=alice).status_code == 200
    metrics = client.get("/admin/metrics", params={"hours": 1}, headers=admin).json()
    assert metrics["requests"] == 1 and metrics["feedback"]["up"] == 1
