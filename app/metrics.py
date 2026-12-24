"""Latency, tokens, cost and errors for every LLM call and every customer message.

MeteredLLM wraps a model and records each call. Calls made while handling one message
are collected with `collect()` and saved together with `save_request()`. Every call is
also written to the application log as one JSON line.
"""

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import psycopg

from app.llm import LLM, ChatTurn, LLMResult, Usage

log = logging.getLogger("shopeasy.metrics")

# The calls of the message being handled. A ContextVar, so concurrent API requests
# (one per worker thread) don't mix their calls.
_calls: ContextVar[list[dict] | None] = ContextVar("llm_calls", default=None)


@contextmanager
def collect() -> Iterator[list[dict]]:
    calls: list[dict] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


def cost_usd(provider: str, model: str, usage: Usage, prices: dict[str, tuple[float, float]]) -> float | None:
    if provider == "ollama":
        return 0.0  # runs locally
    if model not in prices:
        return None  # unknown, never guessed
    per_input, per_output = prices[model]
    return round((usage.input_tokens * per_input + usage.output_tokens * per_output) / 1_000_000, 6)


class MeteredLLM:
    """Same interface as the wrapped LLM; records every call."""

    def __init__(self, inner: LLM, tier: str, prices: dict[str, tuple[float, float]]):
        self.inner = inner
        self.tier = tier
        self.prices = prices
        self.model = inner.model
        self.provider = inner.provider

    def complete(self, system: str, user: str, schema: dict | None = None) -> LLMResult:
        return self._run("complete", lambda: self.inner.complete(system, user, schema))

    def chat(self, system: str, messages: list[dict], tools: list[dict], on_text=None) -> ChatTurn:
        return self._run("chat", lambda: self.inner.chat(system, messages, tools, on_text))

    def _run(self, kind, call):
        start = time.perf_counter()
        result, error = None, None
        try:
            result = call()
            return result
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            raise
        finally:
            usage = getattr(result, "usage", None) or Usage()
            entry = {
                "kind": kind, "tier": self.tier, "provider": self.provider, "model": self.model,
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                "cost_usd": cost_usd(self.provider, self.model, usage, self.prices),
                "error": error,
            }
            log.info("llm_call %s", json.dumps(entry))
            calls = _calls.get()
            if calls is not None:
                calls.append(entry)


def totals(calls: list[dict]) -> dict:
    costs = [c["cost_usd"] for c in calls]
    return {
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        # One unknown price makes the total unknown, rather than quietly too low.
        "cost_usd": None if None in costs else round(sum(costs), 6),
    }


def save_request(conn: psycopg.Connection, *, customer_id: str, conversation_id: str | None,
                 route: str | None, model: str | None, outcome: str, latency_ms: int,
                 calls: list[dict], error: str | None = None, message_id: int | None = None,
                 route_reason: str | None = None) -> int:
    t = totals(calls)
    with conn.transaction():
        request_id = conn.execute(
            "INSERT INTO request_log (customer_id, conversation_id, route, model, outcome, latency_ms, "
            "input_tokens, output_tokens, cost_usd, error, message_id, route_reason) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (customer_id, conversation_id, route, model, outcome, latency_ms,
             t["input_tokens"], t["output_tokens"], t["cost_usd"], error, message_id, route_reason),
        ).fetchone()[0]
        for c in calls:
            conn.execute(
                "INSERT INTO llm_calls (request_id, kind, tier, provider, model, latency_ms, input_tokens, "
                "output_tokens, cost_usd, error) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (request_id, c["kind"], c["tier"], c["provider"], c["model"], c["latency_ms"],
                 c["input_tokens"], c["output_tokens"], c["cost_usd"], c["error"]),
            )
    log.info("request %s", json.dumps({"id": request_id, "customer_id": customer_id, "route": route,
                                       "outcome": outcome, "latency_ms": latency_ms, "error": error, **t}))
    return request_id


def summary(conn: psycopg.Connection, hours: int = 24) -> dict:
    """What the admin page shows, for the last `hours`."""
    since = "created_at > now() - make_interval(hours => %s)"
    row = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE error IS NOT NULL), "
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms), "
        "percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms), "
        "coalesce(sum(input_tokens), 0), coalesce(sum(output_tokens), 0), sum(cost_usd)::float8, "
        "count(*) FILTER (WHERE cost_usd IS NULL AND error IS NULL) "
        f"FROM request_log WHERE {since}", (hours,)).fetchone()
    requests, errors, p50, p95, tokens_in, tokens_out, cost, unpriced = row

    by_route = [
        dict(zip(["route", "model", "requests", "errors", "p50_ms", "tokens", "cost_usd"], r)) for r in conn.execute(
            "SELECT coalesce(route, '-'), coalesce(model, '-'), count(*), count(*) FILTER (WHERE error IS NOT NULL), "
            "percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms), sum(input_tokens + output_tokens), "
            f"sum(cost_usd)::float8 FROM request_log WHERE {since} GROUP BY 1, 2 ORDER BY 3 DESC", (hours,))]
    recent = [
        dict(zip(["id", "created_at", "customer_id", "route", "model", "outcome", "latency_ms", "tokens",
                  "cost_usd", "error"], r)) for r in conn.execute(
            "SELECT id, created_at, customer_id, route, model, outcome, latency_ms, input_tokens + output_tokens, "
            f"cost_usd::float8, error FROM request_log WHERE {since} ORDER BY id DESC LIMIT 20", (hours,))]
    up, down = conn.execute(
        "SELECT count(*) FILTER (WHERE rating = 1), count(*) FILTER (WHERE rating = -1) "
        f"FROM feedback WHERE {since}", (hours,)).fetchone()
    return {
        "hours": hours,
        "feedback": {"up": up, "down": down,
                     "up_rate": round(up / (up + down), 3) if up + down else None},
        "series": series(conn, hours),
        "requests": requests,
        "errors": errors,
        "error_rate": round(errors / requests, 3) if requests else None,
        "latency_ms": {"p50": round(p50) if p50 is not None else None,
                       "p95": round(p95) if p95 is not None else None},
        "tokens": {"input": tokens_in, "output": tokens_out},
        "cost_usd": cost or 0.0,
        "requests_without_price": unpriced,
        "by_route": by_route,
        "recent": recent,
    }


def series(conn: psycopg.Connection, hours: int) -> dict:
    """Requests, errors, latency, cost and feedback per hour (up to 2 days) or per day."""
    unit = "hour" if hours <= 48 else "day"
    params = {"unit": unit, "hours": hours}
    buckets = ("WITH b AS (SELECT generate_series(date_trunc(%(unit)s, now() - make_interval(hours => %(hours)s)), "
               "date_trunc(%(unit)s, now()), ('1 ' || %(unit)s)::interval) AS t) ")
    points = [dict(zip(["t", "requests", "errors", "p50_ms", "p95_ms", "cost_usd"], r)) for r in conn.execute(
        buckets + "SELECT b.t, count(r.id), count(r.id) FILTER (WHERE r.error IS NOT NULL), "
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY r.latency_ms), "
        "percentile_cont(0.95) WITHIN GROUP (ORDER BY r.latency_ms), coalesce(sum(r.cost_usd), 0)::float8 "
        "FROM b LEFT JOIN request_log r ON date_trunc(%(unit)s, r.created_at) = b.t "
        "AND r.created_at > now() - make_interval(hours => %(hours)s) GROUP BY b.t ORDER BY b.t", params)]
    votes = {r[0]: r[1:] for r in conn.execute(
        buckets + "SELECT b.t, count(f.message_id) FILTER (WHERE f.rating = 1), "
        "count(f.message_id) FILTER (WHERE f.rating = -1) FROM b LEFT JOIN feedback f "
        "ON date_trunc(%(unit)s, f.created_at) = b.t AND f.created_at > now() - make_interval(hours => %(hours)s) "
        "GROUP BY b.t", params)}
    for p in points:
        p["p50_ms"] = round(p["p50_ms"]) if p["p50_ms"] is not None else None
        p["p95_ms"] = round(p["p95_ms"]) if p["p95_ms"] is not None else None
        p["thumbs_up"], p["thumbs_down"] = votes.get(p["t"], (0, 0))
    return {"unit": unit, "points": points}
