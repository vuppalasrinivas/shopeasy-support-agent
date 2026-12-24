"""Human decisions on refund requests.

This is the ONLY code that changes a refund's status. It is not a tool and the agent
never imports it: it is used by people, through the CLI and the admin pages.
"""

import psycopg

from app.tools.handlers import dollars


class DecisionError(Exception):
    pass


def list_refunds(conn: psycopg.Connection, status: str | None = "pending_approval") -> list[dict]:
    query = ("SELECT r.id, r.order_id, r.customer_id, c.name, r.amount_cents, r.reason, r.status, "
             "r.created_at, r.decided_by, r.decided_at, r.conversation_id "
             "FROM refund_requests r JOIN customers c ON c.id = r.customer_id")
    params: tuple = ()
    if status:
        query += " WHERE r.status = %s"
        params = (status,)
    keys = ["id", "order_id", "customer_id", "customer_name", "amount_cents", "reason", "status",
            "created_at", "decided_by", "decided_at", "conversation_id"]
    rows = [dict(zip(keys, row)) for row in conn.execute(query + " ORDER BY r.id", params)]
    for r in rows:
        r["amount"] = dollars(r.pop("amount_cents"))
    return rows


def decide_refund(conn: psycopg.Connection, refund_id: int, approve: bool, reviewer: str) -> str:
    reviewer = reviewer.strip()
    if not reviewer:
        raise DecisionError("A reviewer name is required.")
    status = "approved" if approve else "rejected"
    # The WHERE clause makes the decision one-way: only a pending request can change.
    row = conn.execute(
        "UPDATE refund_requests SET status = %s, decided_at = now(), decided_by = %s "
        "WHERE id = %s AND status = 'pending_approval' RETURNING id",
        (status, reviewer, refund_id),
    ).fetchone()
    if row is None:
        raise DecisionError(f"Refund request {refund_id} does not exist or was already decided.")
    return status
