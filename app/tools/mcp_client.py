"""The agent's tools, called through the ShopEasy MCP server (AGENT_TOOLS=mcp).

The agent is synchronous, so the MCP client runs on its own asyncio event loop in a
background thread. The server takes its customer from its launch config, so each customer
gets one server process, started on first use and kept for later messages.

The agent keeps using its usual tools (get_order, create_ticket, request_refund); the
server's search_policies is for other MCP clients, since the agent already retrieves
policies itself before calling the model.
"""

import asyncio
import json
import os
import sys
import threading
from datetime import datetime

import psycopg
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from app.config import PROJECT_ROOT, Settings
from app.mcp_server import META_CONVERSATION, META_URGENCY
from app.tools.registry import TOOLS, ToolResult
from app.tools.schemas import SessionContext

TIMEOUT_S = 60


class McpTools:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, name="mcp-client", daemon=True).start()
        self.sessions: dict[str, tuple[Client, list[dict], asyncio.Event]] = {}
        self.lock = threading.Lock()
        self.tasks: set[asyncio.Task] = set()  # the loop only keeps weak references to tasks

    def definitions(self, customer_id: str) -> list[dict]:
        return self._session(customer_id)[1]

    def run(self, conn: psycopg.Connection, ctx: SessionContext, name: str, raw_input: dict,
            now: datetime | None = None) -> ToolResult:
        # `conn` and `now` are unused: the server has its own connection and clock.
        client = self._session(ctx.customer_id)[0]
        meta = {k: v for k, v in ((META_CONVERSATION, ctx.conversation_id), (META_URGENCY, ctx.urgency)) if v}
        result = self._wait(client.call_tool(name, raw_input, read_timeout_seconds=TIMEOUT_S, meta=meta or None))
        text = "".join(getattr(block, "text", "") for block in result.content)
        if result.is_error:
            return ToolResult(False, text)
        return ToolResult(True, result.structured_content if result.structured_content is not None else json.loads(text))

    def close(self) -> None:
        for _, _, stop in self.sessions.values():
            self.loop.call_soon_threadsafe(stop.set)
        self.sessions.clear()

    def _session(self, customer_id: str) -> tuple[Client, list[dict], asyncio.Event]:
        with self.lock:  # one server process per customer, even with concurrent requests
            if customer_id not in self.sessions:
                self.sessions[customer_id] = self._wait(self._open(customer_id))
            return self.sessions[customer_id]

    def _wait(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(TIMEOUT_S)

    def _params(self, customer_id: str) -> StdioServerParameters:
        env = {**os.environ, "DATABASE_URL": self.settings.database_url, "MCP_CUSTOMER_ID": customer_id}
        return StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_server"],
                                     env=env, cwd=PROJECT_ROOT)

    async def _open(self, customer_id: str) -> tuple[Client, list[dict], asyncio.Event]:
        ready: asyncio.Future = self.loop.create_future()
        stop = asyncio.Event()

        async def hold() -> None:
            # The client must be entered and exited in the same task, so one task holds it open.
            try:
                async with Client(self._params(customer_id), read_timeout_seconds=TIMEOUT_S) as client:
                    listed = await client.list_tools()
                    tools = [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                             for t in listed.tools if t.name in TOOLS]
                    ready.set_result((client, tools, stop))
                    await stop.wait()
            except BaseException as e:
                if ready.done():
                    raise
                ready.set_exception(e)

        task = self.loop.create_task(hold())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return await ready
