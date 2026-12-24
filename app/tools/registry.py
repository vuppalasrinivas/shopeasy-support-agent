"""One place that lists the tools and runs them safely.

`run_tool` is the only entry point, for the agent (Phase 4) and the MCP server (Phase 7).
It validates the raw input from the model, runs the tool with the session context, turns
expected failures into error results the model can read and recover from, and logs the call.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

import psycopg
from pydantic import BaseModel, ValidationError

from app.tools import handlers
from app.tools.schemas import (
    CreateTicketInput,
    GetOrderInput,
    RequestRefundInput,
    SessionContext,
    ToolError,
)

log = logging.getLogger("shopeasy.tools")
Transport = Literal["direct", "mcp"]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable


TOOLS = {
    t.name: t
    for t in [
        Tool("get_order",
             "Look up one of the current customer's orders: status, dates, tracking, items and totals.",
             GetOrderInput, handlers.get_order),
        Tool("create_ticket",
             "Open a support ticket for the current customer when a human needs to follow up.",
             CreateTicketInput, handlers.create_ticket),
        Tool("request_refund",
             "Submit a refund request for one of the current customer's delivered orders. "
             "It is reviewed by a ShopEasy team member; it does not refund immediately.",
             RequestRefundInput, handlers.request_refund),
    ]
}


@dataclass
class ToolResult:
    ok: bool
    content: dict | str  # the tool's data, or an error message for the model


def tool_definitions() -> list[dict]:
    """JSON Schema definitions to send to the LLM."""
    return [{"name": t.name, "description": t.description,
             "input_schema": t.input_model.model_json_schema()} for t in TOOLS.values()]


def format_validation_error(e: ValidationError) -> str:
    parts = [f"{'.'.join(str(x) for x in err['loc']) or 'input'}: {err['msg']}" for err in e.errors()]
    return "Invalid input. " + "; ".join(parts)


def run_tool(conn: psycopg.Connection, ctx: SessionContext, name: str, raw_input: dict,
             now: datetime | None = None, transport: Transport = "direct") -> ToolResult:
    start = time.perf_counter()
    try:
        result = _run(conn, ctx, name, raw_input, now)
    except Exception as e:  # unexpected: log it like any other call, then let it fail
        log_tool_call(conn, ctx, name, ToolResult(False, f"{type(e).__name__}: {e}"), start, transport)
        raise
    log_tool_call(conn, ctx, name, result, start, transport)
    return result


def log_tool_call(conn: psycopg.Connection, ctx: SessionContext, name: str, result: ToolResult,
                  start: float, transport: Transport) -> None:
    """One row in tool_calls and one JSON log line per call, whichever way it arrived."""
    row = {"transport": transport, "customer_id": ctx.customer_id,
           "conversation_id": ctx.conversation_id, "tool": name, "ok": result.ok,
           "error": None if result.ok else str(result.content),
           "latency_ms": round((time.perf_counter() - start) * 1000)}
    log.info("tool_call %s", json.dumps(row))
    try:
        conn.execute("INSERT INTO tool_calls (transport, customer_id, conversation_id, tool, ok, error, "
                     "latency_ms) VALUES (%(transport)s, %(customer_id)s, %(conversation_id)s, %(tool)s, "
                     "%(ok)s, %(error)s, %(latency_ms)s)", row)
    except psycopg.Error:  # losing a log row must not lose the tool's result
        log.exception("could not save tool call")


class DirectTools:
    """The agent's default: run the tools in-process (AGENT_TOOLS=direct)."""

    def definitions(self, customer_id: str) -> list[dict]:
        return tool_definitions()

    def run(self, conn: psycopg.Connection, ctx: SessionContext, name: str, raw_input: dict,
            now: datetime | None = None) -> ToolResult:
        return run_tool(conn, ctx, name, raw_input, now)


def _run(conn: psycopg.Connection, ctx: SessionContext, name: str, raw_input: dict,
         now: datetime | None) -> ToolResult:
    tool = TOOLS.get(name)
    if tool is None:
        return ToolResult(False, f"Unknown tool {name!r}. Available: {', '.join(TOOLS)}.")
    if not isinstance(raw_input, dict):
        return ToolResult(False, "Invalid input. Expected a JSON object.")
    try:
        inp = tool.input_model.model_validate(raw_input)
    except ValidationError as e:
        return ToolResult(False, format_validation_error(e))

    kwargs = {"now": now or datetime.now(timezone.utc)} if name == "request_refund" else {}
    try:
        return ToolResult(True, tool.handler(conn, ctx, inp, **kwargs))
    except ToolError as e:
        return ToolResult(False, str(e))
