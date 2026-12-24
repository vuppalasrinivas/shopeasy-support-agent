"""Command line entry point.

    python -m app.cli ingest [--rebuild]
    python -m app.cli ask "Can I return headphones after 20 days?"
    python -m app.cli setup                      # first start: tables, ingest, seed if empty
    python -m app.cli seed                       # reset the fake store data and demo logins
    python -m app.cli tool get_order '{"order_id": "ORD-10001"}' --customer CUST-001
    python -m app.cli chat --customer CUST-001  # talk to the agent
    python -m app.cli refunds                    # list pending refund requests
    python -m app.cli refunds approve 1 --reviewer "Sam"
"""

import argparse
import json
import time
from contextlib import contextmanager

import httpx

from app.auth import seed_users
from app.config import get_settings
from app.db import SchemaMismatch, connect, init_schema, init_store_schema
from app.rag.ingest import ingest
from app.services import get_agent, get_rag_service, make_embedder
from app.store.approvals import DecisionError, decide_refund, list_refunds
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


def cmd_setup() -> None:
    """Everything a fresh database needs. Safe to run on every start: ingest is
    idempotent and the store is only seeded when it has no customers yet."""
    cmd_ingest(rebuild=False)
    s = get_settings()
    with connect(s.database_url) as conn:
        init_store_schema(conn)
        if conn.execute("SELECT count(*) FROM customers").fetchone()[0] == 0:
            counts = seed(conn)
            print(f"Store seeded: {counts['customers']} customers, {counts['orders']} orders")
        else:
            print("Store already has data; not reseeding")
        if conn.execute("SELECT count(*) FROM users").fetchone()[0] == 0:
            print(f"Demo logins created: {seed_users(conn, s)}")


def cmd_seed() -> None:
    s = get_settings()
    with connect(s.database_url) as conn:
        init_store_schema(conn)
        counts = seed(conn)
        logins = seed_users(conn, s)
    print(f"Store data reset: {counts['customers']} customers, {counts['orders']} orders, {logins} demo logins")


def cmd_tool(name: str, raw_input: str, customer_id: str) -> None:
    with connect(get_settings().database_url) as conn:
        result = run_tool(conn, SessionContext(customer_id), name, json.loads(raw_input))
    print(json.dumps({"ok": result.ok, "content": result.content}, indent=2))


def cmd_chat(customer_id: str) -> None:
    agent = get_agent()
    ctx = SessionContext(customer_id)
    conversation_id = None
    print(f"Chatting as {customer_id}. Empty line to quit.")
    while message := input("\nyou> ").strip():
        start = time.perf_counter()
        reply = agent.respond(ctx, message, conversation_id)
        conversation_id = reply.conversation_id
        print(f"\nagent> {reply.text}")
        for c in reply.citations:
            print(f"  [{c.number}] {c.title}")
        tools = ", ".join(f"{t['name']}({'ok' if t['ok'] else 'error'})" for t in reply.tool_calls)
        c = reply.classification
        print(f"  ({reply.outcome}; {c['topic']}/{c['urgency']}; {reply.route['tier']} model "
              f"{reply.route['model']}; steps={reply.steps}; tools=[{tools}]; "
              f"{time.perf_counter() - start:.1f}s)")


def cmd_refunds(action: str | None, refund_id: int | None, reviewer: str | None) -> None:
    with connect(get_settings().database_url) as conn:
        if action is None:
            for r in list_refunds(conn):
                print(f"{r['id']:>4}  {r['order_id']}  {r['customer_name']:<12} ${r['amount']:>8}  {r['reason']}")
            return
        try:
            status = decide_refund(conn, refund_id, action == "approve", reviewer or "")
        except DecisionError as e:
            raise SystemExit(str(e)) from None
    print(f"Refund request {refund_id}: {status} by {reviewer}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="app.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest_p = sub.add_parser("ingest", help="chunk, embed and store the policy documents")
    ingest_p.add_argument("--rebuild", action="store_true",
                          help="drop and recreate the chunks table (needed after a dimension change)")
    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    sub.add_parser("setup", help="ingest, create store tables, seed if empty (safe to rerun)")
    sub.add_parser("seed", help="create the store tables and reset the fake store data")
    tool = sub.add_parser("tool", help="run a tool as a customer (for manual testing)")
    tool.add_argument("name")
    tool.add_argument("input", help="tool input as JSON")
    tool.add_argument("--customer", required=True, help="session customer id, e.g. CUST-001")
    chat = sub.add_parser("chat", help="chat with the agent as a customer")
    chat.add_argument("--customer", required=True, help="session customer id, e.g. CUST-001")
    refunds = sub.add_parser("refunds", help="list pending refunds, or approve/reject one (human only)")
    refunds.add_argument("action", nargs="?", choices=["approve", "reject"])
    refunds.add_argument("refund_id", nargs="?", type=int)
    refunds.add_argument("--reviewer", help="your name, recorded with the decision")
    args = parser.parse_args()

    with setup_errors_as_messages():
        if args.command == "ingest":
            cmd_ingest(args.rebuild)
        elif args.command == "ask":
            cmd_ask(args.question)
        elif args.command == "setup":
            cmd_setup()
        elif args.command == "seed":
            cmd_seed()
        elif args.command == "tool":
            cmd_tool(args.name, args.input, args.customer)
        elif args.command == "chat":
            cmd_chat(args.customer)
        else:
            if args.action and args.refund_id is None:
                parser.error("refunds approve/reject needs a refund id")
            cmd_refunds(args.action, args.refund_id, args.reviewer)


if __name__ == "__main__":
    main()
