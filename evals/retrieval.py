"""Compare retrieval modes on the eval cases, without calling an LLM (Phase 8).

    python -m evals.retrieval                          # vector, hybrid, hybrid_rerank
    python -m evals.retrieval --modes vector hybrid    # skip the reranker

For every case with expected chunks: embed the question once, run each mode, and score
hit@k, recall@k and MRR (the same graders as evals.run). Also times each search and the
reranker's one-off model load. Everything runs locally, so the cost is $0 apart from the
embedding call, which is the same for every mode.

Writes evals/results/retrieval/<timestamp>.json (a subfolder, so the admin Evals page,
which lists full eval runs, doesn't show it) and prints a table.
"""

import argparse
import json
import statistics
import time
from datetime import datetime

from app.config import get_settings
from app.db import connect, init_schema
from app.rag.ingest import ingest
from app.rag.rerank import load_reranker
from app.rag.retrieve import make_retriever
from evals.cases import load_cases
from evals.graders import grade_retrieval
from evals.run import RESULTS_DIR, git_commit

MODES = ["vector", "hybrid", "hybrid_rerank"]


def ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def main() -> None:
    from app.cli import setup_errors_as_messages
    from app.rag.embeddings import make_embedder

    parser = argparse.ArgumentParser(prog="evals.retrieval")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()

    s = get_settings()
    embedder = make_embedder(s)
    cases = [c for c in load_cases(policies_dir=s.policies_dir) if c.expected_chunks]
    with setup_errors_as_messages(), connect(s.database_url) as conn:
        init_schema(conn, s.embedding_dim)  # adds the full-text column on an old database
        ingest(conn, embedder, s.policies_dir)

        reranker_load_ms = None
        if "hybrid_rerank" in args.modes:
            start = time.perf_counter()
            load_reranker(s.reranker_model)  # downloads the model the first time
            reranker_load_ms = ms(time.perf_counter() - start)

        searches = {m: make_retriever(s.model_copy(update={"retrieval_mode": m})) for m in args.modes}
        rows, embed_times = [], []
        for case in cases:
            start = time.perf_counter()
            vector = embedder.embed_query(case.question)
            embed_times.append(time.perf_counter() - start)
            row = {"id": case.id, "category": case.category, "expected": case.expected_chunks}
            for mode, search in searches.items():
                start = time.perf_counter()
                found = search(conn, case.question, vector, s.top_k)
                row[mode] = {"ms": ms(time.perf_counter() - start), "ids": [c.id for c in found],
                             **grade_retrieval(case, [c.id for c in found])}
            rows.append(row)

    summary = {}
    for mode in args.modes:
        results = [r[mode] for r in rows]
        times = sorted(r["ms"] for r in results)
        summary[mode] = {
            "hit_at_k": round(sum(r["hit"] for r in results) / len(results), 3),
            "recall_at_k": round(statistics.mean(r["recall"] for r in results), 3),
            "mrr": round(statistics.mean(r["reciprocal_rank"] for r in results), 3),
            "search_ms_p50": round(statistics.median(times), 1),
            "search_ms_p95": times[int(0.95 * (len(times) - 1))],
            "cost_usd": 0.0,  # local search and reranker; the embedding call is shared
        }
    changed = [{"id": r["id"], **{m: r[m]["reciprocal_rank"] for m in args.modes}}
               for r in rows if len({r[m]["reciprocal_rank"] for m in args.modes}) > 1]
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"embedding_model": embedder.model, "top_k": s.top_k, "candidates": s.retrieval_candidates,
                   "rrf_k": s.rrf_k, "reranker": s.reranker_model if reranker_load_ms is not None else None,
                   "cases": len(cases), "git_commit": git_commit()},
        "embed_ms_p50": ms(statistics.median(embed_times)),
        "reranker_load_ms": reranker_load_ms,
        "modes": summary,
        "cases_that_differ": changed,
        "rows": rows,
    }
    out_dir = RESULTS_DIR / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{datetime.now():%Y-%m-%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"{len(cases)} cases, top_k={s.top_k}, embedding {embedder.model} (p50 {report['embed_ms_p50']} ms)")
    print(f"{'mode':<15}{'hit@k':>8}{'recall':>8}{'MRR':>8}{'p50 ms':>9}{'p95 ms':>9}")
    for mode, m in summary.items():
        print(f"{mode:<15}{m['hit_at_k']:>8}{m['recall_at_k']:>8}{m['mrr']:>8}"
              f"{m['search_ms_p50']:>9}{m['search_ms_p95']:>9}")
    if reranker_load_ms is not None:
        print(f"reranker model load (once per process): {reranker_load_ms} ms")
    print(f"{len(changed)} cases ranked differently across modes. Saved {path}")


if __name__ == "__main__":
    main()
