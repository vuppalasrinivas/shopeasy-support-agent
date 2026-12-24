"""Read-only queries behind the admin pages: tickets, conversations, eval runs.

Refund decisions live in app/store/approvals.py and metrics in app/metrics.py.
"""

import json
import re
from pathlib import Path

import psycopg

SOURCE_TAG = re.compile(r'<source id="(\d+)" title="([^"]*)">')


def _rows(cursor, keys: list[str]) -> list[dict]:
    return [dict(zip(keys, row)) for row in cursor]


def list_tickets(conn: psycopg.Connection, topic: str | None, urgency: str | None,
                 status: str | None) -> list[dict]:
    where, params = [], []
    for column, value in (("t.category", topic), ("t.urgency", urgency), ("t.status", status)):
        if value:
            where.append(f"{column} = %s")
            params.append(value)
    query = ("SELECT t.id, t.customer_id, c.name, t.order_id, t.category, t.urgency, t.status, t.subject, "
             "t.description, t.conversation_id, t.created_at FROM tickets t JOIN customers c ON c.id = t.customer_id")
    if where:
        query += " WHERE " + " AND ".join(where)
    rows = _rows(conn.execute(query + " ORDER BY t.id DESC LIMIT 500", params),
                 ["id", "customer_id", "customer_name", "order_id", "topic", "urgency", "status", "subject",
                  "description", "conversation_id", "created_at"])
    for r in rows:
        r["ref"] = f"TKT-{r['id']:06d}"
    return rows


def list_conversations(conn: psycopg.Connection, limit: int = 100) -> list[dict]:
    return _rows(conn.execute(
        """SELECT c.id, c.customer_id, cu.name, c.created_at,
                  (SELECT max(created_at) FROM messages m WHERE m.conversation_id = c.id),
                  (SELECT count(*) FROM messages m WHERE m.conversation_id = c.id AND m.role = 'user'),
                  (SELECT outcome FROM request_log r WHERE r.conversation_id = c.id ORDER BY r.id DESC LIMIT 1),
                  -- one unknown price makes the total unknown, as everywhere else
                  (SELECT CASE WHEN count(*) FILTER (WHERE r.cost_usd IS NULL AND r.error IS NULL) > 0 THEN NULL
                               ELSE coalesce(sum(r.cost_usd), 0) END::float8
                     FROM request_log r WHERE r.conversation_id = c.id),
                  (SELECT count(*) FILTER (WHERE f.rating = 1) FROM feedback f
                     JOIN messages m ON m.id = f.message_id WHERE m.conversation_id = c.id),
                  (SELECT count(*) FILTER (WHERE f.rating = -1) FROM feedback f
                     JOIN messages m ON m.id = f.message_id WHERE m.conversation_id = c.id)
             FROM conversations c JOIN customers cu ON cu.id = c.customer_id
            ORDER BY 5 DESC NULLS LAST LIMIT %s""", (limit,)),
        ["id", "customer_id", "customer_name", "created_at", "last_message_at", "turns", "last_outcome",
         "cost_usd", "thumbs_up", "thumbs_down"])


def _tool_result(content: str):
    if content.startswith("Error: "):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


def conversation_detail(conn: psycopg.Connection, conversation_id: str) -> dict | None:
    """Every customer turn, step by step: classifier, retrieval, route, each LLM call with
    its tokens and latency, each tool call with its input and result, and the answer."""
    head = conn.execute(
        "SELECT c.id, c.customer_id, cu.name, c.created_at FROM conversations c "
        "JOIN customers cu ON cu.id = c.customer_id WHERE c.id = %s", (conversation_id,)).fetchone()
    if head is None:
        return None
    messages = _rows(conn.execute(
        "SELECT id, role, content, display, classification, created_at FROM messages "
        "WHERE conversation_id = %s ORDER BY id", (conversation_id,)),
        ["id", "role", "content", "display", "classification", "created_at"])
    requests = {r["message_id"]: r for r in _rows(conn.execute(
        "SELECT id, message_id, route, model, route_reason, outcome, latency_ms, input_tokens, output_tokens, "
        "cost_usd::float8, error FROM request_log WHERE conversation_id = %s AND message_id IS NOT NULL",
        (conversation_id,)),
        ["id", "message_id", "route", "model", "route_reason", "outcome", "latency_ms", "input_tokens",
         "output_tokens", "cost_usd", "error"])}
    calls: dict[int, list[dict]] = {}
    for c in _rows(conn.execute(
            "SELECT request_id, kind, tier, model, latency_ms, input_tokens, output_tokens, cost_usd::float8, error "
            "FROM llm_calls WHERE request_id = ANY(%s) ORDER BY id", ([r["id"] for r in requests.values()],)),
            ["request_id", "kind", "tier", "model", "latency_ms", "input_tokens", "output_tokens", "cost_usd",
             "error"]):
        calls.setdefault(c.pop("request_id"), []).append(c)
    feedback = dict(conn.execute(
        "SELECT f.message_id, f.rating FROM feedback f JOIN messages m ON m.id = f.message_id "
        "WHERE m.conversation_id = %s", (conversation_id,)).fetchall())

    # Split into turns: each starts at a customer message.
    groups: list[list[dict]] = []
    for m in messages:
        if m["role"] == "user" or not groups:
            groups.append([])
        groups[-1].append(m)

    turns = []
    for group in groups:
        user = group[0]
        request = requests.get(user["id"])
        request_calls = calls.get(request["id"], []) if request else []
        chat_calls = iter([c for c in request_calls if c["kind"] == "chat"])
        steps: list[dict] = [
            {"kind": "classify", "result": user["classification"],
             "calls": [c for c in request_calls if c["kind"] == "complete"]},
            {"kind": "retrieve", "sources": [title for _, title in SOURCE_TAG.findall(user["content"]["content"])]},
        ]
        if request:
            steps.append({"kind": "route", "tier": request["route"], "model": request["model"],
                          "reason": request["route_reason"]})
        inputs: dict[str, object] = {}
        answer = None
        for m in group[1:]:
            content = m["content"]
            if m["role"] == "assistant" and content.get("provider"):  # written by a model
                steps.append({"kind": "llm", "call": next(chat_calls, None), "text": content["content"],
                              "tool_calls": [{"name": c["name"], "input": c["input"]} for c in content["tool_calls"]]})
                inputs.update({c["id"]: c["input"] for c in content["tool_calls"]})
            elif m["role"] == "tool":
                steps += [{"kind": "tool", "name": r["name"], "input": inputs.get(r["call_id"]),
                           "ok": not r["is_error"], "result": _tool_result(r["content"])} for r in content["results"]]
            if m["role"] == "assistant" and m["display"] is not None:
                answer = {"message_id": m["id"], "text": m["display"], "feedback": feedback.get(m["id"])}
        turns.append({"message_id": user["id"], "text": user["display"], "created_at": user["created_at"],
                      "request": request, "steps": steps, "answer": answer})

    return {"id": head[0], "customer_id": head[1], "customer_name": head[2], "created_at": head[3],
            "turns": turns}


# ---- eval runs (files written by evals/run.py) ----

def _stems(results_dir: Path) -> list[str]:
    return sorted((p.name.removesuffix(".summary.json") for p in results_dir.glob("*.summary.json")),
                  reverse=True)


def list_eval_runs(results_dir: Path) -> list[dict]:
    runs = []
    for stem in _stems(results_dir):
        s = json.loads((results_dir / f"{stem}.summary.json").read_text())
        config = s.get("config", {})
        runs.append({
            "run": stem,
            "created_at": s.get("created_at"),
            "system": config.get("system"),
            "llm": config.get("llm"),
            "small_llm": config.get("small_llm"),
            "routing": config.get("routing"),
            "judge": config.get("judge"),
            "cases": s.get("cases"),
            "code_graders_pass": s.get("answer", {}).get("code_graders_pass"),
            "judge_pass": s.get("judge", {}).get("pass"),
            "retrieval_hit": s.get("retrieval", {}).get("hit_at_k"),
            "latency_s": s.get("latency_s"),
            "usage": s.get("usage"),
        })
    return runs


def failed_checks(checks: dict) -> list[str]:
    return [k for k, v in checks.items() if (k.endswith("_ok") or k == "idk_correct") and v is False]


def eval_run(results_dir: Path, run: str) -> dict | None:
    if run not in _stems(results_dir):  # only names we listed: no paths from the request
        return None
    summary = json.loads((results_dir / f"{run}.summary.json").read_text())
    rows_path = results_dir / f"{run}.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line] if rows_path.exists() else []
    failures = []
    for r in rows:
        judge_failed = bool(r.get("judge")) and r["judge"].get("verdict") == "FAIL"
        if r["status"] == "error" or (r["status"] == "ok" and (not r["checks"]["passed"] or judge_failed)):
            checks = r.get("checks", {})
            failures.append({
                "id": r["id"], "category": r["category"], "question": r["question"], "status": r["status"],
                "outcome": r.get("outcome"), "answer": r.get("answer"), "error": r.get("error"),
                "failed_checks": failed_checks(checks) + (["judge"] if judge_failed else []),
                "missing": checks.get("missing", []), "forbidden_found": checks.get("forbidden_found", []),
                "judge_reason": r["judge"].get("reason") if judge_failed else None,
            })
    return {"run": run, "summary": summary, "rows": len(rows), "failures": failures}
