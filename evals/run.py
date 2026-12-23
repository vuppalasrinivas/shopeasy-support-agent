"""Run all evals and save dated results.

    python -m evals.run                 # all non-pending cases, with the LLM judge
    python -m evals.run --no-judge      # code graders only (faster)
    python -m evals.run --ids T01 U05   # a few cases while debugging

Writes evals/results/<timestamp>_<model>.jsonl (one row per case) and a matching
.summary.json, then prints the summary.
"""

import argparse
import json
import re
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

from app.config import Settings, get_settings
from app.db import connect, init_schema
from app.llm import LLM
from app.rag.answer import RagService
from app.rag.ingest import ingest
from evals.cases import EvalCase, load_cases
from evals.graders import grade_answer, grade_retrieval
from evals.judge import judge

RESULTS_DIR = Path(__file__).parent / "results"


def run_case(case: EvalCase, service: RagService, judge_llm: LLM | None) -> dict:
    row = {"id": case.id, "category": case.category, "question": case.question}
    if case.pending:
        return {**row, "status": "pending", "requires": case.requires}

    start = time.perf_counter()
    try:
        answer = service.ask(case.question)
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
        retrieval=grade_retrieval(case, [c.id for c in answer.retrieved]),
        checks=grade_answer(case, answer),
        judge=None,
    )
    if judge_llm and answer.outcome == "answered":
        try:
            row["judge"] = judge(judge_llm, case.question, answer.retrieved, answer.text)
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

    return {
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


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_eval(cases: list[EvalCase], service: RagService, judge_llm: LLM | None,
             config: dict, out_dir: Path = RESULTS_DIR) -> tuple[Path, dict]:
    rows = []
    for i, case in enumerate(cases, 1):
        row = run_case(case, service, judge_llm)
        rows.append(row)
        status = row.get("outcome") or row["status"]
        passed = row.get("checks", {}).get("passed")
        print(f"[{i:>2}/{len(cases)}] {case.id:<4} {status:<18} "
              f"{'' if passed is None else ('PASS' if passed else 'FAIL')}", flush=True)

    summary = {"created_at": datetime.now().isoformat(timespec="seconds"), "config": config,
               **summarize(rows)}
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y-%m-%d_%H%M%S}_{re.sub(r'[^A-Za-z0-9.-]+', '-', config['llm'])}"
    results_path = out_dir / f"{stem}.jsonl"
    results_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return results_path, summary


def describe(s: Settings, judge_llm: LLM | None, service: RagService) -> dict:
    return {
        "llm": service.llm.model,
        "embedding_model": service.embedder.model,
        "judge": judge_llm.model if judge_llm else None,
        "top_k": s.top_k,
        "min_similarity": s.min_similarity,
        "git_commit": git_commit(),
    }


def print_summary(summary: dict) -> None:
    print("\n" + json.dumps({k: v for k, v in summary.items() if k != "created_at"}, indent=2))


def main() -> None:
    from app.cli import setup_errors_as_messages
    from app.services import make_judge_llm, make_rag_service

    parser = argparse.ArgumentParser(prog="evals.run")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--ids", nargs="*", help="only run these case ids")
    args = parser.parse_args()

    s = get_settings()
    cases = load_cases(policies_dir=s.policies_dir)
    if args.ids:
        cases = [c for c in cases if c.id in set(args.ids)]

    service = make_rag_service(s)
    with setup_errors_as_messages():
        with connect(s.database_url) as conn:  # make sure the index matches the documents
            init_schema(conn, s.embedding_dim)
            ingest(conn, service.embedder, s.policies_dir)
    judge_llm = None if args.no_judge else make_judge_llm(s)

    path, summary = run_eval(cases, service, judge_llm, describe(s, judge_llm, service))
    print_summary(summary)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
