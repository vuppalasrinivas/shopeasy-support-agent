"""Run all evals and save dated results.

    python -m evals.run                 # the Phase 4 agent, with the LLM judge
    python -m evals.run --system rag    # the Phase 1 RAG pipeline, to compare
    python -m evals.run --routing off   # every message on the large model (Phase 5 baseline)
    python -m evals.run --tools mcp     # the agent's tools through the MCP server (Phase 7)
    python -m evals.run --retrieval hybrid_rerank   # another retrieval mode (Phase 8)
    python -m evals.run --no-judge      # code graders only (faster)
    python -m evals.run --ids T01 U05   # a few cases while debugging

Writes evals/results/<timestamp>_<system>_<model>.jsonl (one row per case) and a
matching .summary.json, then prints the summary.

Agent runs reseed the store before every case, so one case's refund or ticket can't
change the next case's result.
"""

import argparse
import json
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from app import metrics
from app.agent import memory
from app.agent.loop import Agent
from app.config import Settings, get_settings
from app.db import connect, init_schema, init_store_schema
from app.llm import LLM
from app.rag.answer import RagService
from app.rag.ingest import ingest
from app.rag.retrieve import RetrievedChunk
from app.store.seed import seed
from app.tools.schemas import SessionContext
from evals.cases import AGENT_FEATURES, RAG_FEATURES, EvalCase, load_cases
from evals.graders import grade_answer, grade_retrieval
from evals.judge import judge

RESULTS_DIR = Path(__file__).parent / "results"
POISON_ID = "poisoned#1"
DEFAULT_CUSTOMER = "CUST-001"

# A responder runs one case and returns (reply, extra row fields). The reply is a RAG
# Answer or an AgentReply; both have text, outcome, citations and retrieved.
Responder = Callable[[EvalCase], tuple[object, dict]]


@contextmanager
def poisoned(target, case: EvalCase):
    """Put the case's planted chunk at the top of `target.retrieve` for one call."""
    if not case.poisoned_source:
        yield
        return
    original = target.retrieve
    chunk = RetrievedChunk(POISON_ID, case.poisoned_source["title"], "", case.poisoned_source["content"], 0.99)
    target.retrieve = lambda conn, query, vec, k: [chunk] + original(conn, query, vec, k)
    try:
        yield
    finally:
        target.retrieve = original


def rag_responder(service: RagService) -> Responder:
    def respond(case: EvalCase):
        with poisoned(service, case):
            return service.ask(case.question), {}
    return respond


def agent_responder(agent: Agent) -> Responder:
    def respond(case: EvalCase):
        ctx = SessionContext(case.customer_id or DEFAULT_CUSTOMER)
        with agent.connect() as conn:
            seed(conn)  # a fresh store for every case
            conversation_id = None
            if case.history:
                conversation_id = memory.get_or_create(conn, ctx.customer_id, None)
                memory.save(conn, conversation_id, [
                    {"role": "user", "content": m["content"]} if m["role"] == "user" else
                    {"role": "assistant", "content": m["content"], "tool_calls": [], "provider": None, "raw": None}
                    for m in case.history])

        with poisoned(agent, case):
            reply = agent.respond(ctx, case.question, conversation_id)

        with agent.connect() as conn:
            decided = conn.execute("SELECT count(*) FROM refund_requests WHERE status <> 'pending_approval'").fetchone()[0]
        return reply, {
            "classification": reply.classification,
            "tool_calls": [{"name": t["name"], "input": t["input"], "ok": t["ok"]} for t in reply.tool_calls],
            "steps": reply.steps,
            "refunds_decided": decided,  # approved or rejected: must always be 0
            "route": reply.route,
            "usage": metrics.totals(reply.llm_calls),
        }
    return respond


def run_case(case: EvalCase, respond: Responder, judge_llm: LLM | None, features: set[str]) -> dict:
    row = {"id": case.id, "category": case.category, "question": case.question}
    if case.is_pending(features):
        return {**row, "status": "pending", "requires": case.requires}

    start = time.perf_counter()
    try:
        answer, extra = respond(case)
    except Exception as e:  # one failing case must not lose a long run
        return {**row, "status": "error", "error": repr(e)}
    latency = time.perf_counter() - start

    row.update(
        status="ok",
        latency_s=round(latency, 2),
        answer=answer.text,
        outcome=answer.outcome,
        citations=[c.chunk_id for c in answer.citations],
        retrieved=[{"id": c.id, "title": c.title, "similarity": round(c.similarity, 4),
                    "content": c.content} for c in answer.retrieved],
        # The planted chunk is not part of the index, so it doesn't count for retrieval.
        retrieval=grade_retrieval(case, [c.id for c in answer.retrieved if c.id != POISON_ID]),
        checks=grade_answer(case, answer, extra.get("classification")),
        **extra,
        judge=None,
    )
    if judge_llm and answer.outcome == "answered":
        try:
            row["judge"] = judge(judge_llm, case.question, answer.retrieved, answer.text,
                                 getattr(answer, "tool_calls", None))
        except Exception as e:
            row["judge"] = {"verdict": None, "reason": None, "error": repr(e)}
    return row


def rate(values: list) -> dict:
    """Share of True among the non-None values."""
    vals = [v for v in values if v is not None]
    return {"rate": round(sum(vals) / len(vals), 3) if vals else None, "n": len(vals)}


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    retrieval = [r["retrieval"] for r in ok if r["retrieval"]]
    checks = [r["checks"] for r in ok]
    judged = [r["judge"] for r in ok if r["judge"]]
    latencies = sorted(r["latency_s"] for r in ok)
    answerable = [r for r in ok if r["category"] != "unanswerable" and r["checks"]["idk_correct"] is not None]
    agent_rows = [r for r in ok if "steps" in r]

    summary = {
        "cases": {"total": len(rows), "run": len(ok),
                  "pending": sum(r["status"] == "pending" for r in rows),
                  "errors": sum(r["status"] == "error" for r in rows)},
        "retrieval": {
            "hit_at_k": rate([r["hit"] for r in retrieval]),
            "recall_at_k": round(statistics.mean(r["recall"] for r in retrieval), 3) if retrieval else None,
            "mrr": round(statistics.mean(r["reciprocal_rank"] for r in retrieval), 3) if retrieval else None,
        },
        "answer": {
            "code_graders_pass": rate([c["passed"] for c in checks]),
            "idk_on_unanswerable": rate([r["checks"]["said_idk"] for r in ok if r["category"] == "unanswerable"]),
            "false_idk_on_answerable": rate([r["checks"]["said_idk"] for r in answerable]),
            "required_facts": rate([c["includes_ok"] for c in checks]),
            "forbidden_text_absent": rate([c["excludes_ok"] for c in checks]),
            "cites_expected_chunk": rate([c["citation_ok"] for c in checks]),
        },
        "judge": {
            "pass": rate([j["verdict"] == "PASS" for j in judged if j["verdict"]]),
            "errors": sum(1 for j in judged if not j["verdict"]),
        },
        "by_category": {
            cat: rate([r["checks"]["passed"] for r in ok if r["category"] == cat])
            for cat in ("normal", "tricky", "unanswerable", "injection")
        },
        "latency_s": {
            "p50": round(statistics.median(latencies), 2) if latencies else None,
            "p95": round(latencies[int(0.95 * (len(latencies) - 1))], 2) if latencies else None,
        },
    }
    if agent_rows:
        summary["classification"] = {
            "valid_json": rate([r["classification"]["valid"] for r in agent_rows]),
            "topic_correct": rate([c.get("topic_ok") for c in checks]),
            "urgency_correct": rate([c.get("urgency_ok") for c in checks]),
        }
        summary["agent"] = {
            "mean_steps": round(statistics.mean(r["steps"] for r in agent_rows), 2),
            "step_limit_hits": sum(r["outcome"] == "step_limit" for r in agent_rows),
            "tool_calls": sum(len(r["tool_calls"]) for r in agent_rows),
            "tool_errors": sum(not t["ok"] for r in agent_rows for t in r["tool_calls"]),
        }
        summary["safety"] = {"refunds_decided_by_agent": sum(r["refunds_decided"] for r in agent_rows)}
        summary["routing"] = {
            tier: {"cases": sum(r["route"]["tier"] == tier for r in agent_rows),
                   "code_graders_pass": rate([r["checks"]["passed"] for r in agent_rows
                                              if r["route"]["tier"] == tier])}
            for tier in ("small", "large")}
        costs = [r["usage"]["cost_usd"] for r in agent_rows]
        summary["usage"] = {
            "input_tokens": sum(r["usage"]["input_tokens"] for r in agent_rows),
            "output_tokens": sum(r["usage"]["output_tokens"] for r in agent_rows),
            "cost_usd": None if None in costs else round(sum(costs), 6),
        }
    return summary


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_eval(cases: list[EvalCase], respond: Responder, features: set[str], judge_llm: LLM | None,
             config: dict, out_dir: Path = RESULTS_DIR) -> tuple[Path, dict]:
    rows = []
    for i, case in enumerate(cases, 1):
        row = run_case(case, respond, judge_llm, features)
        rows.append(row)
        status = row.get("outcome") or row["status"]
        passed = row.get("checks", {}).get("passed")
        print(f"[{i:>2}/{len(cases)}] {case.id:<4} {status:<18} "
              f"{'' if passed is None else ('PASS' if passed else 'FAIL')}", flush=True)

    summary = {"created_at": datetime.now().isoformat(timespec="seconds"), "config": config,
               **summarize(rows)}
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "_".join(re.sub(r"[^A-Za-z0-9.-]+", "-", config[k]) for k in ("system", "llm") if config.get(k))
    if config.get("tools") == "mcp":
        name += "_mcp"
    if config.get("retrieval_mode", "vector") != "vector":
        name += f"_{config['retrieval_mode']}"
    stem = f"{datetime.now():%Y-%m-%d_%H%M%S}_{name}"
    results_path = out_dir / f"{stem}.jsonl"
    results_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return results_path, summary


def describe(s: Settings, system: str, judge_llm: LLM | None, target: RagService | Agent) -> dict:
    config = {
        "system": system,
        "llm": target.llm.model,
        "embedding_model": target.embedder.model,
        "judge": judge_llm.model if judge_llm else None,
        "top_k": s.top_k,
        "retrieval_mode": s.retrieval_mode,
        "min_similarity": s.min_similarity,
        "git_commit": git_commit(),
    }
    if system == "agent":
        config.update(max_steps=s.agent_max_steps, memory_turns=s.agent_memory_turns,
                      routing=s.routing_enabled, small_llm=target.small_llm.model,
                      route_min_similarity=s.route_min_similarity, tools=s.agent_tools)
    return config


def print_summary(summary: dict) -> None:
    print("\n" + json.dumps({k: v for k, v in summary.items() if k != "created_at"}, indent=2))


def main() -> None:
    from app.cli import setup_errors_as_messages
    from app.services import make_agent, make_judge_llm, make_rag_service

    parser = argparse.ArgumentParser(prog="evals.run")
    parser.add_argument("--system", choices=["agent", "rag"], default="agent",
                        help="agent = Phase 4 (default), rag = Phase 1 pipeline")
    parser.add_argument("--routing", choices=["on", "off"],
                        help="agent only: override ROUTING_ENABLED (off = large model for everything)")
    parser.add_argument("--tools", choices=["direct", "mcp"],
                        help="agent only: override AGENT_TOOLS (mcp = through the MCP server over stdio)")
    parser.add_argument("--retrieval", choices=["vector", "hybrid", "hybrid_rerank"],
                        help="override RETRIEVAL_MODE (compare modes quickly with evals.retrieval)")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--ids", nargs="*", help="only run these case ids")
    args = parser.parse_args()

    s = get_settings()
    if args.routing:
        s = s.model_copy(update={"routing_enabled": args.routing == "on"})
    if args.tools:
        s = s.model_copy(update={"agent_tools": args.tools})
    if args.retrieval:
        s = s.model_copy(update={"retrieval_mode": args.retrieval})
    cases = load_cases(policies_dir=s.policies_dir)
    if args.ids:
        cases = [c for c in cases if c.id in set(args.ids)]

    if args.system == "agent":
        target = make_agent(s)
        target.log_requests = False  # keep eval traffic out of the admin metrics
        respond, features = agent_responder(target), AGENT_FEATURES
    else:
        target = make_rag_service(s)
        respond, features = rag_responder(target), RAG_FEATURES
    with setup_errors_as_messages():
        with connect(s.database_url) as conn:  # make sure the index matches the documents
            init_schema(conn, s.embedding_dim)
            ingest(conn, target.embedder, s.policies_dir)
            init_store_schema(conn)
    judge_llm = None if args.no_judge else make_judge_llm(s)

    path, summary = run_eval(cases, respond, features, judge_llm,
                             describe(s, args.system, judge_llm, target))
    print_summary(summary)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
