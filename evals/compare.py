"""Compare two eval runs case by case, e.g. routing off (baseline) vs routing on, or the
agent's tools direct (baseline) vs through MCP.

    python -m evals.compare evals/results/<baseline>.jsonl evals/results/<new>.jsonl

Prints the pass rates, cost and latency of both runs and every case that changed.
Exits with status 1 if the new run's code-grader pass rate on the shared cases drops by
more than --max-drop (default 0.05, about 2 of 43 cases), so it can gate a change.
"""

import argparse
import json
import sys
from pathlib import Path


def load_rows(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if r["status"] == "ok"}


def load_summary(path: Path) -> dict:
    summary = path.with_name(path.name.removesuffix(".jsonl") + ".summary.json")
    return json.loads(summary.read_text()) if summary.exists() else {}


def compare(base: dict[str, dict], new: dict[str, dict]) -> dict:
    shared = sorted(base.keys() & new.keys())

    def pass_rate(rows):
        return round(sum(rows[i]["checks"]["passed"] for i in shared) / len(shared), 3) if shared else None

    changed = [{"id": i, "base": base[i]["checks"]["passed"], "new": new[i]["checks"]["passed"],
                "new_route": (new[i].get("route") or {}).get("tier")}
               for i in shared if base[i]["checks"]["passed"] != new[i]["checks"]["passed"]]
    return {"shared_cases": len(shared), "base_pass": pass_rate(base), "new_pass": pass_rate(new),
            "fixed": [c for c in changed if c["new"]], "broken": [c for c in changed if not c["new"]]}


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals.compare")
    parser.add_argument("base", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--max-drop", type=float, default=0.05)
    args = parser.parse_args()

    result = compare(load_rows(args.base), load_rows(args.new))
    for name, path in (("base", args.base), ("new", args.new)):
        s = load_summary(path)
        print(f"{name}: {path.name}\n  routing={s.get('config', {}).get('routing')} "
              f"tools={s.get('config', {}).get('tools', 'direct')} "
              f"retrieval={s.get('config', {}).get('retrieval_mode', 'vector')} "
              f"usage={s.get('usage')} latency_s={s.get('latency_s')} judge={s.get('judge', {}).get('pass')}")
    print(f"\ncode graders on {result['shared_cases']} shared cases: "
          f"{result['base_pass']} -> {result['new_pass']}")
    for label in ("broken", "fixed"):
        for c in result[label]:
            print(f"  {label}: {c['id']} (new route: {c['new_route']})")

    if result["base_pass"] is not None and result["base_pass"] - result["new_pass"] > args.max_drop:
        print(f"\nQuality dropped by more than {args.max_drop}.")
        sys.exit(1)


if __name__ == "__main__":
    main()
