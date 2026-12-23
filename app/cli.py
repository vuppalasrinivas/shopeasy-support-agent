"""Command line entry point.

    python -m app.cli ingest [--rebuild]
    python -m app.cli ask "Can I return headphones after 20 days?"
    python -m app.cli seed                       # reset the fake store data
    python -m app.cli tool get_order '{"order_id": "ORD-10001"}' --customer CUST-001
"""

import argparse
import json
import time
from contextlib import contextmanager

import httpx

from app.config import get_settings
from app.db import SchemaMismatch, connect, init_schema, init_store_schema
from app.rag.ingest import ingest
from app.services import get_rag_service, make_embedder
from app.store.seed import seed
from app.tools.registry import run_tool
from app.tools.schemas import SessionContext


@contextmanager
def setup_errors_as_messages():
    """Turn the two common setup mistakes into one-line messages instead of tracebacks."""
    try:
        yield
    except httpx.ConnectError as e:
        raise SystemExit(f"Can't reach a model server ({e}). Using Ollama? Check that "
                         f"`ollama serve` is running at {get_settings().ollama_url}.") from None
    except SchemaMismatch as e:
        raise SystemExit(str(e)) from None


def cmd_ingest(rebuild: bool) -> None:
    s = get_settings()
    embedder = make_embedder(s)
    with connect(s.database_url) as conn:
        init_schema(conn, s.embedding_dim, rebuild=rebuild)
        report = ingest(conn, embedder, s.policies_dir)
    print(f"model={embedder.model} chunks={report.total} embedded={report.embedded} "
          f"unchanged={report.unchanged} deleted={report.deleted}")


def cmd_ask(question: str) -> None:
    service = get_rag_service()
    start = time.perf_counter()
    answer = service.ask(question)
    elapsed = time.perf_counter() - start

    print(f"\n{answer.text}\n")
    for c in answer.citations:
        print(f"  [{c.number}] {c.title}  ({c.chunk_id})")
    print(f"\noutcome: {answer.outcome}   llm: {service.llm.model}   time: {elapsed:.1f}s")
    print("retrieved:", ", ".join(f"{c.id} {c.similarity:.3f}" for c in answer.retrieved))


def cmd_seed() -> None:
    with connect(get_settings().database_url) as conn:
        init_store_schema(conn)
        counts = seed(conn)
    print(f"Store data reset: {counts['customers']} customers, {counts['orders']} orders")


def cmd_tool(name: str, raw_input: str, customer_id: str) -> None:
    with connect(get_settings().database_url) as conn:
        result = run_tool(conn, SessionContext(customer_id), name, json.loads(raw_input))
    print(json.dumps({"ok": result.ok, "content": result.content}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="app.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest_p = sub.add_parser("ingest", help="chunk, embed and store the policy documents")
    ingest_p.add_argument("--rebuild", action="store_true",
                          help="drop and recreate the chunks table (needed after a dimension change)")
    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    sub.add_parser("seed", help="create the store tables and reset the fake store data")
    tool = sub.add_parser("tool", help="run a tool as a customer (for manual testing)")
    tool.add_argument("name")
    tool.add_argument("input", help="tool input as JSON")
    tool.add_argument("--customer", required=True, help="session customer id, e.g. CUST-001")
    args = parser.parse_args()

    with setup_errors_as_messages():
        if args.command == "ingest":
            cmd_ingest(args.rebuild)
        elif args.command == "ask":
            cmd_ask(args.question)
        elif args.command == "seed":
            cmd_seed()
        else:
            cmd_tool(args.name, args.input, args.customer)


if __name__ == "__main__":
    main()
