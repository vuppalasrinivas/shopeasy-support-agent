"""How much time MCP adds to a tool call, with no model involved (Phase 7).

    python -m evals.tool_latency --calls 200

Runs the same get_order call N times in-process (DirectTools) and N times through the MCP
server over stdio (McpTools), and prints the server's start-up time and the per-call
p50/p95. It needs only the database (run `python -m app.cli setup` first). These are
timings of the tool path, not eval scores: run `evals.run --tools direct|mcp` for those.
"""

import argparse
import json
import statistics
import time

from app.config import get_settings
from app.db import connect
from app.tools.mcp_client import McpTools
from app.tools.registry import DirectTools
from app.tools.schemas import SessionContext

CTX = SessionContext("CUST-001")
CALL = ("get_order", {"order_id": "ORD-10001"})


def timings_ms(run, n: int) -> dict:
    times = []
    for _ in range(n):
        start = time.perf_counter()
        result = run()
        times.append((time.perf_counter() - start) * 1000)
        assert result.ok, result.content
    times.sort()
    return {"calls": n, "p50_ms": round(statistics.median(times), 2),
            "p95_ms": round(times[int(0.95 * (n - 1))], 2), "mean_ms": round(statistics.mean(times), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals.tool_latency")
    parser.add_argument("--calls", type=int, default=200)
    args = parser.parse_args()

    s = get_settings()
    conn = connect(s.database_url)
    direct, mcp = DirectTools(), McpTools(s)
    try:
        start = time.perf_counter()
        mcp.definitions(CTX.customer_id)  # starts the server process and lists its tools
        startup_ms = round((time.perf_counter() - start) * 1000, 1)
        report = {
            "mcp_server_startup_ms": startup_ms,
            "direct": timings_ms(lambda: direct.run(conn, CTX, *CALL), args.calls),
            "mcp_stdio": timings_ms(lambda: mcp.run(conn, CTX, *CALL), args.calls),
        }
    finally:
        mcp.close()
    report["mcp_overhead_p50_ms"] = round(report["mcp_stdio"]["p50_ms"] - report["direct"]["p50_ms"], 2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
