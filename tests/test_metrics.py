"""Latency, tokens, cost and errors: unit tests plus the Postgres summary."""

import pytest

from app import metrics
from app.llm import ChatTurn, LLMResult, Usage
from app.metrics import MeteredLLM, cost_usd

PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50)}


class StubLLM:
    def __init__(self, model="claude-opus-5-5", provider="anthropic", error=None):
        self.model, self.provider, self.error = model, provider, error

    def complete(self, system, user, schema=None):
        if self.error:
            raise self.error
        return LLMResult("ok", usage=Usage(1000, 200))

    def chat(self, system, messages, tools, on_text=None):
        return ChatTurn("hi", usage=Usage(3000, 100))


def test_cost_from_price_table_local_is_free_and_unknown_is_none():
    assert cost_usd("anthropic", "claude-opus-5-5", Usage(1_000_000, 100_000), PRICES) == 6.0
    assert cost_usd("anthropic", "claude-haiku-5-5", Usage(2000, 1000), PRICES) == 0.0007
    assert cost_usd("ollama", "llama3.2:3b", Usage(5000, 500), PRICES) == 0.0
    assert cost_usd("anthropic", "claude-unknown", Usage(10, 10), PRICES) is None


def test_metered_llm_records_each_call_inside_collect():
    llm = MeteredLLM(StubLLM(), "large", PRICES)
    llm.complete("s", "u")  # outside collect(): logged, but not attached to a request
    with metrics.collect() as calls:
        assert llm.complete("s", "u").text == "ok"
        llm.chat("s", [], [])

    assert [c["kind"] for c in calls] == ["complete", "chat"]
    first = calls[0]
    assert first["tier"] == "large" and first["model"] == "claude-opus-5-5"
    assert (first["input_tokens"], first["output_tokens"]) == (1000, 200)
    assert first["cost_usd"] == 0.008 and first["error"] is None
    assert isinstance(first["latency_ms"], int)
    assert metrics.totals(calls) == {"input_tokens": 4000, "output_tokens": 300, "cost_usd": 0.022}


def test_metered_llm_records_errors_and_reraises():
    llm = MeteredLLM(StubLLM(error=TimeoutError("slow")), "small", PRICES)
    with metrics.collect() as calls, pytest.raises(TimeoutError):
        llm.complete("s", "u")
    assert calls[0]["error"] == "TimeoutError: slow"
    assert calls[0]["input_tokens"] == 0


def test_one_unknown_price_makes_the_total_unknown():
    calls = [{"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.5},
             {"input_tokens": 1, "output_tokens": 1, "cost_usd": None}]
    assert metrics.totals(calls)["cost_usd"] is None


def test_save_request_and_summary(store):
    store.execute("TRUNCATE request_log CASCADE")
    call = {"kind": "chat", "tier": "small", "provider": "anthropic", "model": "claude-haiku-5-5",
            "latency_ms": 100, "input_tokens": 1000, "output_tokens": 100, "cost_usd": 0.00015, "error": None}
    for latency in (100, 200, 300):
        metrics.save_request(store, customer_id="CUST-001", conversation_id="c1", route="small",
                             model="claude-haiku-5-5", outcome="answered", latency_ms=latency, calls=[call])
    metrics.save_request(store, customer_id="CUST-002", conversation_id=None, route=None, model=None,
                         outcome="error", latency_ms=50, calls=[], error="ConnectError: down")

    s = metrics.summary(store, hours=1)

    assert s["requests"] == 4 and s["errors"] == 1 and s["error_rate"] == 0.25
    assert s["latency_ms"] == {"p50": 150, "p95": 285}
    assert s["tokens"] == {"input": 3000, "output": 300}
    assert s["cost_usd"] == pytest.approx(0.00045)
    assert s["by_route"][0]["route"] == "small" and s["by_route"][0]["requests"] == 3
    assert s["recent"][0]["error"] == "ConnectError: down"
    assert store.execute("SELECT count(*) FROM llm_calls").fetchone()[0] == 3
