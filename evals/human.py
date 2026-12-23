"""Grade answers by hand and measure how well the LLM judge agrees with you.

    python -m evals.human grade              # grade 10 judged answers from the latest run
    python -m evals.human agreement          # judge vs human: agreement, Cohen's kappa

If the judge disagrees with you often, its pass rate is not worth reporting.
"""

import argparse
import json
import random
from pathlib import Path

from evals.run import RESULTS_DIR

GRADES_DIR = Path(__file__).parent / "human_grades"


def latest_results() -> Path:
    runs = sorted(RESULTS_DIR.glob("*.jsonl"))
    if not runs:
        raise SystemExit("No results yet. Run: python -m evals.run")
    return runs[-1]


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def grades_path(results: Path) -> Path:
    return GRADES_DIR / results.name


def load_grades(results: Path) -> dict[str, dict]:
    path = grades_path(results)
    return {g["id"]: g for g in load_rows(path)} if path.exists() else {}


def pick_sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    judged = [r for r in rows if r.get("judge") and r["judge"].get("verdict")]
    return random.Random(seed).sample(judged, min(n, len(judged)))


def grade(results: Path, n: int) -> None:
    rows = pick_sample(load_rows(results), n)
    done = load_grades(results)
    GRADES_DIR.mkdir(exist_ok=True)
    print(f"Grading {len(rows)} answers from {results.name}. Judge verdicts are hidden.\n"
          "PASS = every claim is supported by the sources AND it answers the question.\n")

    with grades_path(results).open("a") as out:
        for i, row in enumerate(rows, 1):
            if row["id"] in done:
                continue
            print("=" * 80)
            print(f"[{i}/{len(rows)}] {row['id']}  QUESTION: {row['question']}\n")
            for j, src in enumerate(row["retrieved"], 1):
                print(f"  --- source [{j}] {src['title']}\n  {src['content'].replace(chr(10), chr(10) + '  ')}\n")
            print(f"ANSWER: {row['answer']}\n")
            label = ""
            while label not in ("p", "f"):
                label = input("PASS or FAIL? [p/f]: ").strip().lower()
            note = input("note (optional): ").strip()
            out.write(json.dumps({"id": row["id"], "human": "PASS" if label == "p" else "FAIL",
                                  "note": note}) + "\n")
            out.flush()
    print(f"\nSaved to {grades_path(results)}")


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Agreement corrected for chance. 1 = perfect, 0 = no better than chance."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(a == b for a, b in pairs) / n
    labels = {a for a, _ in pairs} | {b for _, b in pairs}
    expected = sum((sum(a == lab for a, _ in pairs) / n) * (sum(b == lab for _, b in pairs) / n)
                   for lab in labels)
    if expected == 1:
        return None  # everyone gave the same single label: kappa is undefined
    return (observed - expected) / (1 - expected)


def agreement(results: Path) -> dict:
    rows = {r["id"]: r for r in load_rows(results)}
    grades = load_grades(results)
    if not grades:
        raise SystemExit(f"No human grades for {results.name}. Run: python -m evals.human grade")

    pairs, disagreements = [], []
    for case_id, g in grades.items():
        verdict = rows[case_id]["judge"]["verdict"]
        pairs.append((g["human"], verdict))
        if g["human"] != verdict:
            disagreements.append({"id": case_id, "human": g["human"], "judge": verdict,
                                  "judge_reason": rows[case_id]["judge"]["reason"], "note": g["note"]})

    kappa = cohen_kappa(pairs)
    return {
        "graded": len(pairs),
        "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 3),
        "cohen_kappa": None if kappa is None else round(kappa, 3),
        "human_pass_rate": round(sum(a == "PASS" for a, _ in pairs) / len(pairs), 3),
        "judge_pass_rate": round(sum(b == "PASS" for _, b in pairs) / len(pairs), 3),
        "disagreements": disagreements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals.human")
    parser.add_argument("command", choices=["grade", "agreement"])
    parser.add_argument("results", nargs="?", type=Path, help="results .jsonl (default: latest)")
    parser.add_argument("--n", type=int, default=10, help="how many answers to grade")
    args = parser.parse_args()
    results = args.results or latest_results()

    if args.command == "grade":
        grade(results, args.n)
    else:
        print(json.dumps(agreement(results), indent=2))


if __name__ == "__main__":
    main()
