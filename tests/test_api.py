import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent import memory
from app.agent.loop import AgentReply
from app.api import app, get_db
from app.auth import seed_users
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


# ---- logins (Phase 6) ----

@pytest.fixture
def api(store, settings, tmp_path):
    seed_users(store, settings)
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(update={"evals_results_dir": tmp_path})
    app.dependency_overrides[get_db] = lambda: store
    return TestClient(app)


def login(client, email, password="demo-customer"):
    resp = client.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


ALICE = "alice@example.com"
BOB = "bob@example.com"
ADMIN = "admin@shopeasy.test"


def as_admin(client):
    return login(client, ADMIN, "demo-admin")


def test_login_returns_a_session_for_the_right_user(api, store):
    resp = api.post("/auth/login", json={"email": " Alice@Example.com ", "password": "demo-customer"})
    body = resp.json()
    assert body["user"] == {"id": 2, "email": ALICE, "name": "Alice Chen", "role": "customer",
                            "customer_id": "CUST-001"}
    me = api.get("/auth/me", headers={"Authorization": f"Bearer {body['token']}"}).json()
    assert me["customer_id"] == "CUST-001"
    # Only a hash of the token is stored.
    assert body["token"] not in {r[0] for r in store.execute("SELECT token_hash FROM sessions")}


@pytest.mark.parametrize("email,password", [(ALICE, "wrong"), ("nobody@example.com", "demo-customer")])
def test_bad_logins_get_the_same_answer(api, email, password):
    resp = api.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 401 and resp.json()["detail"] == "Wrong email or password."


def test_logout_and_expiry_end_the_session(api, store):
    headers = login(api, ALICE)
    assert api.post("/auth/logout", headers=headers).status_code == 204
    assert api.get("/auth/me", headers=headers).status_code == 401

    headers = login(api, ALICE)
    store.execute("UPDATE sessions SET expires_at = now() - interval '1 minute'")
    assert api.get("/auth/me", headers=headers).status_code == 401


PROTECTED = [("get", "/auth/me"), ("post", "/chat"), ("post", "/chat/stream"), ("get", "/me/requests"),
             ("post", "/me/feedback"), ("get", "/admin/refunds"), ("post", "/admin/refunds/1/decision"),
             ("get", "/admin/tickets"), ("get", "/admin/conversations"), ("get", "/admin/conversations/x"),
             ("get", "/admin/metrics"), ("get", "/admin/evals"), ("get", "/admin/evals/x")]
ADMIN_ONLY = [(m, p) for m, p in PROTECTED if p.startswith("/admin")]


@pytest.mark.parametrize("method,path", PROTECTED)
def test_every_endpoint_needs_a_login(api, method, path):
    assert getattr(api, method)(path).status_code == 401
    assert getattr(api, method)(path, headers={"Authorization": "Bearer made-up"}).status_code == 401


@pytest.mark.parametrize("method,path", ADMIN_ONLY)
def test_customers_cannot_use_admin_endpoints(api, method, path):
    kwargs = {"json": {"approve": True}} if method == "post" else {}
    assert getattr(api, method)(path, headers=login(api, ALICE), **kwargs).status_code == 403


def test_the_admin_has_no_customer_endpoints(api):
    headers = as_admin(api)
    assert api.post("/chat", json={"message": "hi"}, headers=headers).status_code == 403
    assert api.get("/me/requests", headers=headers).status_code == 403


# ---- /chat ----

class StubAgent:
    def __init__(self, error=None, reply=None):
        self.error = error
        self.reply = reply
        self.calls = []

    def respond(self, ctx, message, conversation_id=None, on_event=None):
        self.calls.append((ctx.customer_id, message, conversation_id))
        if on_event:
            on_event({"type": "status", "text": "Reading your message"})
            on_event({"type": "delta", "text": "Deliv"})
        if self.error:
            raise self.error
        return self.reply or AgentReply(
            "Delivered.", "answered", "conv-1", {"topic": "order", "urgency": "low", "valid": True},
            tool_calls=[{"name": "get_order", "input": {}, "ok": True, "content": {"order_id": "ORD-10001"}}],
            steps=2, message_id=7)


def with_agent(agent):
    app.dependency_overrides[get_agent] = lambda: agent
    return agent


def test_chat_uses_the_session_customer_not_the_request(api):
    agent = with_agent(StubAgent())
    resp = api.post("/chat", json={"message": " where is my order? ", "customer_id": "CUST-002"},
                    headers={**login(api, ALICE), "X-Customer-Id": "CUST-002"})
    assert resp.status_code == 200
    assert agent.calls == [("CUST-001", "where is my order?", None)]


def test_chat_cannot_continue_someone_elses_conversation(api, store):
    conversation_id = memory.get_or_create(store, "CUST-001", None)
    agent = with_agent(StubAgent())
    for path in ("/chat", "/chat/stream"):
        resp = api.post(path, json={"message": "hi", "conversation_id": conversation_id}, headers=login(api, BOB))
        assert resp.status_code == 404
    assert agent.calls == []


def test_chat_payload_has_cards_citation_text_route_and_usage(api):
    chunk = RetrievedChunk("refunds#eligibility", "Refund Policy", "Eligibility", "Most items: 30 days.", 0.7)
    reply = AgentReply(
        "Submitted for review [1].", "answered", "conv-1", {"topic": "returns", "urgency": "medium", "valid": True},
        citations=[Citation(1, chunk.id, chunk.title)], retrieved=[chunk],
        tool_calls=[{"name": "get_order", "input": {}, "ok": False, "content": "not found"},
                    {"name": "request_refund", "input": {}, "ok": True,
                     "content": {"refund_request_id": "RFD-000001", "status": "pending_approval"}}],
        steps=3, route={"tier": "large", "model": "m", "reason": "r"}, latency_ms=1234, message_id=9,
        llm_calls=[{"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.0}])
    with_agent(StubAgent(reply=reply))

    body = api.post("/chat", json={"message": "refund"}, headers=login(api, ALICE)).json()

    assert body["message_id"] == 9 and body["reply"] == "Submitted for review [1]."
    assert body["citations"] == [{"number": 1, "chunk_id": "refunds#eligibility",
                                  "title": "Refund Policy - Eligibility", "text": "Most items: 30 days."}]
    # Only successful tool calls become cards.
    assert body["cards"] == [{"type": "refund", "refund_request_id": "RFD-000001", "status": "pending_approval"}]
    assert body["route"]["tier"] == "large" and body["latency_ms"] == 1234
    assert body["usage"] == {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.0}


def sse_events(resp) -> list[dict]:
    return [json.loads(line.removeprefix("data: ")) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_chat_stream_sends_progress_then_the_checked_reply(api):
    with_agent(StubAgent())
    resp = api.post("/chat/stream", json={"message": "where is my order?"}, headers=login(api, ALICE))
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = sse_events(resp)
    assert [e["type"] for e in events] == ["status", "delta", "done"]
    assert events[-1]["reply"] == "Delivered." and events[-1]["message_id"] == 7
    assert events[-1]["cards"] == [{"type": "order", "order_id": "ORD-10001"}]


@pytest.mark.parametrize("error,status", [(httpx.ConnectError("refused"), 503), (RuntimeError("boom"), 500)])
def test_chat_stream_reports_errors_as_an_event(api, error, status):
    with_agent(StubAgent(error=error))
    events = sse_events(api.post("/chat/stream", json={"message": "hi"}, headers=login(api, ALICE)))
    assert events[-1]["type"] == "error" and events[-1]["status"] == status
    assert "boom" not in events[-1]["detail"]  # internal errors are not shown to customers


def test_unreachable_model_server_on_chat_returns_503(api):
    with_agent(StubAgent(error=httpx.ConnectError("refused")))
    assert api.post("/chat", json={"message": "hi"}, headers=login(api, ALICE)).status_code == 503


# ---- customer pages ----

def test_customers_only_see_their_own_requests(api, store):
    run_tool(store, SessionContext("CUST-001"), "request_refund",
             {"order_id": "ORD-10001", "reason": "Stopped working."}, now=NOW)
    alice = api.get("/me/requests", headers=login(api, ALICE)).json()
    assert [(r["ref"], r["status"], r["amount"]) for r in alice["refunds"]] == [("RFD-000001", "pending_approval", "79.99")]
    assert api.get("/me/requests", headers=login(api, BOB)).json() == {"refunds": [], "tickets": []}


def test_feedback_only_on_your_own_replies(api, store):
    conversation_id = memory.get_or_create(store, "CUST-001", None)
    user_id, reply_id = memory.save(store, conversation_id, [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!", "tool_calls": [], "provider": "x", "raw": None}],
        displays={0: "hi", 1: "Hello!"})
    alice, bob = login(api, ALICE), login(api, BOB)

    assert api.post("/me/feedback", json={"message_id": reply_id, "rating": 1}, headers=alice).status_code == 200
    assert api.post("/me/feedback", json={"message_id": reply_id, "rating": -1}, headers=alice).status_code == 200
    assert store.execute("SELECT rating FROM feedback").fetchall() == [(-1,)]
    assert api.post("/me/feedback", json={"message_id": reply_id, "rating": 1}, headers=bob).status_code == 404
    assert api.post("/me/feedback", json={"message_id": user_id, "rating": 1}, headers=alice).status_code == 404
    assert api.post("/me/feedback", json={"message_id": reply_id, "rating": 5}, headers=alice).status_code == 422
    api.post("/me/feedback", json={"message_id": reply_id, "rating": 0}, headers=alice)
    assert store.execute("SELECT count(*) FROM feedback").fetchone()[0] == 0


# ---- admin ----

def test_admin_approves_a_refund_once_as_themselves(api, store):
    run_tool(store, SessionContext("CUST-001"), "request_refund",
             {"order_id": "ORD-10001", "reason": "Stopped working."}, now=NOW)
    headers = as_admin(api)
    [pending] = api.get("/admin/refunds", headers=headers).json()
    assert (pending["order_id"], pending["customer_name"], pending["amount"]) == ("ORD-10001", "Alice Chen", "79.99")
    assert pending["order"]["items"][0]["name"] == "Wireless Headphones"

    ok = api.post(f"/admin/refunds/{pending['id']}/decision", json={"approve": True, "reviewer": "Mallory"},
                  headers=headers)
    assert ok.json() == {"id": pending["id"], "status": "approved", "decided_by": "Sam (Support Lead)"}
    again = api.post(f"/admin/refunds/{pending['id']}/decision", json={"approve": False}, headers=headers)
    assert again.status_code == 409
    assert api.get("/admin/refunds", headers=headers).json() == []
    assert api.get("/admin/refunds", params={"status": ""}, headers=headers).json()[0]["status"] == "approved"
    assert api.get("/admin/refunds", params={"status": "bogus"}, headers=headers).status_code == 422


def test_admin_filters_tickets(api, store):
    for urgency, category in (("high", "billing"), ("low", "shipping")):
        run_tool(store, SessionContext("CUST-001", urgency=urgency), "create_ticket",
                 {"category": category, "subject": "Need help", "description": "Something went wrong."})
    store.execute("UPDATE tickets SET status = 'closed' WHERE category = 'shipping'")
    headers = as_admin(api)

    def refs(**params):
        return [(t["topic"], t["urgency"], t["status"]) for t in api.get("/admin/tickets", params=params,
                                                                         headers=headers).json()]
    assert refs() == [("shipping", "low", "closed"), ("billing", "high", "open")]
    assert refs(topic="billing") == [("billing", "high", "open")]
    assert refs(urgency="low", status="closed") == [("shipping", "low", "closed")]
    assert refs(status="open", urgency="low") == []
    assert api.get("/admin/tickets", params={"topic": "x"}, headers=headers).status_code == 422


def test_admin_metrics_include_series_and_feedback(api, store):
    store.execute("TRUNCATE request_log CASCADE")
    body = api.get("/admin/metrics", params={"hours": 6}, headers=as_admin(api)).json()
    assert body["requests"] == 0 and body["error_rate"] is None
    assert body["feedback"] == {"up": 0, "down": 0, "up_rate": None}
    assert body["series"]["unit"] == "hour" and len(body["series"]["points"]) in (6, 7)
    assert api.get("/admin/metrics", params={"hours": 0}, headers=as_admin(api)).status_code == 422


def test_admin_evals_list_runs_and_failed_cases(api, tmp_path):
    (tmp_path / "2026-12-24_100000_agent_m.summary.json").write_text(json.dumps({
        "created_at": "2026-12-24T10:00:00", "config": {"system": "agent", "llm": "m", "routing": True},
        "cases": {"total": 2, "run": 2}, "answer": {"code_graders_pass": {"rate": 0.5, "n": 2}},
        "judge": {"pass": {"rate": None, "n": 0}}, "retrieval": {"hit_at_k": {"rate": 1.0, "n": 2}}}))
    rows = [
        {"id": "N01", "category": "normal", "question": "q1", "status": "ok", "answer": "a",
         "checks": {"passed": True, "includes_ok": True}, "judge": None},
        {"id": "N02", "category": "normal", "question": "q2", "status": "ok", "answer": "b", "outcome": "answered",
         "checks": {"passed": False, "includes_ok": False, "missing": ["30 days"], "excludes_ok": True},
         "judge": None}]
    (tmp_path / "2026-12-24_100000_agent_m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    headers = as_admin(api)

    [run] = api.get("/admin/evals", headers=headers).json()
    assert run["run"] == "2026-12-24_100000_agent_m" and run["code_graders_pass"]["rate"] == 0.5
    detail = api.get(f"/admin/evals/{run['run']}", headers=headers).json()
    assert [(f["id"], f["failed_checks"], f["missing"]) for f in detail["failures"]] == [
        ("N02", ["includes_ok"], ["30 days"])]
    assert api.get("/admin/evals/..%2Fsecrets", headers=headers).status_code == 404
