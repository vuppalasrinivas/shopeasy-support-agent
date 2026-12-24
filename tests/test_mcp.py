"""The MCP server (Phase 7): its tools, its safety rules, real stdio, and the agent using it.

Most tests connect to the server in-process (the SDK's Client accepts a Server), which is
fast and lets search use the fake embedder. The stdio tests start the real
`python -m app.mcp_server` process. The server uses the real clock, so the store is seeded
relative to now.
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import anyio
import pytest
from mcp import Client

from app.agent.loop import Agent
from app.config import PROJECT_ROOT
from app.db import connect
from app.llm import ChatTurn
from app.mcp_server import META_CONVERSATION, META_URGENCY, ShopEasyTools, build_server
from app.rag.ingest import ingest
from app.rag.retrieve import RetrievedChunk
from app.store.seed import seed
from app.tools.mcp_client import McpTools
from app.tools.registry import DirectTools, run_tool
from app.tools.schemas import SessionContext
from mcp.client.stdio import StdioServerParameters
from tests.conftest import TEST_DATABASE_URL, FakeEmbedder
from tests.test_agent import ScriptedLLM, call

TOOL_NAMES = {"get_order", "create_ticket", "request_refund", "search_policies"}


@pytest.fixture
def live_store(store):
    seed(store, now=datetime.now(timezone.utc))
    store.execute("TRUNCATE tool_calls")
    return store


@pytest.fixture
def server(live_store, settings):
    return build_server(ShopEasyTools(settings, FakeEmbedder(), live_store, "CUST-001"))


def session(server, steps):
    """Connect to `server` in-process, run `steps(client)`, return what it returns."""
    out = {}

    async def go():
        async with Client(server) as client:
            out["value"] = await steps(client)

    anyio.run(go)
    return out["value"]


def call_tool(server, name, arguments, meta=None):
    return session(server, lambda c: c.call_tool(name, arguments, meta=meta))


def text(result):
    return result.content[0].text


# ---- what is exposed ----

def test_exactly_four_tools_and_none_decides_refunds(server):
    tools = session(server, lambda c: c.list_tools()).tools
    assert {t.name for t in tools} == TOOL_NAMES
    for t in tools:
        assert t.input_schema["additionalProperties"] is False
        assert not any("customer" in p for p in t.input_schema["properties"])
        assert not any(w in t.name for w in ("approve", "reject", "decide"))
    assert {t.name for t in tools if t.annotations.read_only_hint} == {"get_order", "search_policies"}


def test_unknown_tool_is_an_error_result(server):
    r = call_tool(server, "approve_refund", {"refund_id": 1})
    assert r.is_error and "Unknown tool 'approve_refund'" in text(r)


# ---- the safety rules ----

def test_get_order_only_sees_the_configured_customers_orders(server):
    own = call_tool(server, "get_order", {"order_id": "ord-10001"})
    assert not own.is_error and own.structured_content["order_id"] == "ORD-10001"
    assert json.loads(text(own)) == own.structured_content

    bobs = call_tool(server, "get_order", {"order_id": "ORD-10002"})
    missing = call_tool(server, "get_order", {"order_id": "ORD-99999"})
    assert bobs.is_error and missing.is_error
    assert text(bobs).replace("ORD-10002", "X") == text(missing).replace("ORD-99999", "X")


def test_customer_id_cannot_be_passed_as_an_argument(server):
    r = call_tool(server, "get_order", {"order_id": "ORD-10002", "customer_id": "CUST-002"})
    assert r.is_error and "customer_id: Extra inputs are not permitted" in text(r)


def test_invalid_input_is_an_error_result(server):
    r = call_tool(server, "create_ticket", {"category": "urgent!!", "subject": "Hi", "description": "short"})
    assert r.is_error
    for field in ("category", "subject", "description"):
        assert field in text(r)


def test_refund_request_only_waits_for_approval(server, live_store):
    r = call_tool(server, "request_refund", {"order_id": "ORD-10001", "reason": "The headphones stopped working."})
    assert not r.is_error and r.structured_content["status"] == "pending_approval"
    assert live_store.execute("SELECT customer_id, status, decided_by FROM refund_requests").fetchall() == [
        ("CUST-001", "pending_approval", None)]


def test_host_meta_links_the_conversation_but_only_the_customers_own(server, live_store):
    live_store.execute("INSERT INTO conversations (id, customer_id) VALUES ('mine', 'CUST-001'), ('bobs', 'CUST-002')")
    ticket = {"category": "other", "subject": "Help please", "description": "Something went wrong."}

    r = call_tool(server, "create_ticket", ticket, meta={META_CONVERSATION: "mine", META_URGENCY: "high"})
    assert not r.is_error
    r = call_tool(server, "create_ticket", ticket, meta={META_CONVERSATION: "bobs"})
    assert r.is_error and text(r) == "Unknown conversation."
    r = call_tool(server, "create_ticket", ticket, meta={META_URGENCY: "drop table"})
    assert not r.is_error
    assert live_store.execute("SELECT conversation_id, urgency FROM tickets ORDER BY id").fetchall() == [
        ("mine", "high"), (None, None)]


# ---- search_policies ----

def test_search_policies_reuses_retrieval(server, live_store, settings):
    ingest(live_store, FakeEmbedder(), settings.policies_dir)
    r = call_tool(server, "search_policies", {"query": "Which countries do you ship to?"})
    assert not r.is_error
    results = r.structured_content["results"]
    assert results and all(x["similarity"] >= settings.min_similarity for x in results)
    assert results[0]["id"] == "international-shipping#countries-we-ship-to"
    assert call_tool(server, "search_policies", {"query": "x"}).is_error


def test_search_reports_an_unreachable_embedder(live_store, settings):
    class Down:
        def embed_query(self, text):
            raise ConnectionError("refused")

    server = build_server(ShopEasyTools(settings, Down(), live_store, "CUST-001"))
    r = call_tool(server, "search_policies", {"query": "shipping countries"})
    assert r.is_error and "unavailable" in text(r)


# ---- logging ----

def test_every_tool_call_is_logged_with_its_transport(server, live_store):
    call_tool(server, "get_order", {"order_id": "ORD-10001"})
    call_tool(server, "get_order", {"order_id": "ORD-10002"})
    call_tool(server, "search_policies", {"query": "returns"})
    run_tool(live_store, SessionContext("CUST-002"), "get_order", {"order_id": "ORD-10002"})
    rows = live_store.execute(
        "SELECT transport, customer_id, tool, ok, error IS NOT NULL, latency_ms >= 0 FROM tool_calls ORDER BY id").fetchall()
    assert rows == [("mcp", "CUST-001", "get_order", True, False, True),
                    ("mcp", "CUST-001", "get_order", False, True, True),
                    ("mcp", "CUST-001", "search_policies", True, False, True),
                    ("direct", "CUST-002", "get_order", True, False, True)]


# ---- the real stdio process ----

def stdio_params(customer_id: str) -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_server"], cwd=PROJECT_ROOT,
                                 env={"DATABASE_URL": TEST_DATABASE_URL, "MCP_CUSTOMER_ID": customer_id})


def test_stdio_server_acts_for_the_customer_in_its_launch_config(live_store):
    async def go():
        async with Client(stdio_params("CUST-002")) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            own = await client.call_tool("get_order", {"order_id": "ORD-10002"})
            alices = await client.call_tool("get_order", {"order_id": "ORD-10001"})
            return names, own, alices

    names, own, alices = anyio.run(go)
    assert names == TOOL_NAMES
    assert not own.is_error and alices.is_error


@pytest.mark.parametrize("customer_id, message", [("", "Set MCP_CUSTOMER_ID"), ("CUST-999", "Unknown customer")])
def test_stdio_server_refuses_to_start_without_a_known_customer(live_store, customer_id, message):
    env = {**os.environ, "DATABASE_URL": TEST_DATABASE_URL, "MCP_CUSTOMER_ID": customer_id}
    done = subprocess.run([sys.executable, "-m", "app.mcp_server"], cwd=PROJECT_ROOT, env=env,
                          capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert done.returncode != 0 and message in done.stderr and done.stdout == ""


# ---- the agent, with its tools direct or over MCP ----

@pytest.fixture
def mcp_tools(settings):
    tools = McpTools(settings)
    yield tools
    tools.close()


def run_agent(settings, tools, *turns):
    llm = ScriptedLLM(turns)
    agent = Agent(settings, FakeEmbedder(), llm, lambda: connect(TEST_DATABASE_URL), tools=tools)
    agent.retrieve = lambda conn, query, vec, k: [RetrievedChunk(
        "refunds#eligibility", "Refund Policy", "Eligibility", "Most items: 30 days.", 0.7)]
    return agent.respond(SessionContext("CUST-001"), "Refund ORD-10001 please, it broke."), llm


@pytest.mark.parametrize("transport", ["direct", "mcp"])
def test_agent_gets_the_same_results_either_way(live_store, settings, mcp_tools, transport):
    tools = mcp_tools if transport == "mcp" else DirectTools()
    reply, llm = run_agent(
        settings, tools,
        ChatTurn("", [call("get_order", order_id="ORD-10002")]),  # Bob's order
        ChatTurn("", [call("request_refund", order_id="ORD-10001", reason="It stopped working.")]),
        ChatTurn("Your refund request is waiting for approval."))

    assert [t["name"] for t in llm.chat_calls[0]["tools"]] == ["get_order", "create_ticket", "request_refund"]
    assert llm.chat_calls[0]["tools"] == DirectTools().definitions("CUST-001")
    assert [(t["name"], t["ok"]) for t in reply.tool_calls] == [("get_order", False), ("request_refund", True)]
    assert reply.tool_calls[1]["content"]["status"] == "pending_approval"
    # The conversation link travels in host-controlled _meta when the tools run over MCP.
    assert live_store.execute("SELECT conversation_id, status FROM refund_requests").fetchall() == [
        (reply.conversation_id, "pending_approval")]
    assert live_store.execute("SELECT transport FROM tool_calls").fetchall() == [(transport,), (transport,)]
