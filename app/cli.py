"""Command line entry point.

    python -m app.cli ingest [--rebuild]
    python -m app.cli ask "Can I return headphones after 20 days?"
"""

import argparse
import time

import httpx

from app.config import get_settings
from app.db import SchemaMismatch, connect, init_schema
from app.rag.ingest import ingest
from app.services import get_rag_service, make_embedder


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


def main() -> None:
    parser = argparse.ArgumentParser(prog="app.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest_p = sub.add_parser("ingest", help="chunk, embed and store the policy documents")
    ingest_p.add_argument("--rebuild", action="store_true",
                          help="drop and recreate the chunks table (needed after a dimension change)")
    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    args = parser.parse_args()

    try:
        if args.command == "ingest":
            cmd_ingest(args.rebuild)
        else:
            cmd_ask(args.question)
    except httpx.ConnectError as e:
        s = get_settings()
        raise SystemExit(f"Can't reach a model server ({e}). Using Ollama? Check that "
                         f"`ollama serve` is running at {s.ollama_url}.")
    except SchemaMismatch as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
