"""One place that lists the tools and runs them safely.

`run_tool` is the only entry point the agent (Phase 4) will use. It validates the raw
input from the model, runs the tool with the session context, and turns expected
failures into error results the model can read and recover from.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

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
             now: datetime | None = None) -> ToolResult:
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
