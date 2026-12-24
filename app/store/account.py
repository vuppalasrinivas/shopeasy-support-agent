"""What a logged-in customer can see and do outside the chat itself.

Every query takes the customer id from the session and filters on it.
"""

import psycopg

from app.tools.handlers import dollars


def my_requests(conn: psycopg.Connection, customer_id: str) -> dict:
    refunds = [
        {"id": r[0], "ref": f"RFD-{r[0]:06d}", "order_id": r[1], "amount": dollars(r[2]), "status": r[3],
         "created_at": r[4], "decided_at": r[5]}
        for r in conn.execute(
            "SELECT id, order_id, amount_cents, status, created_at, decided_at FROM refund_requests "
            "WHERE customer_id = %s ORDER BY id DESC", (customer_id,))]
    tickets = [
        {"id": t[0], "ref": f"TKT-{t[0]:06d}", "subject": t[1], "category": t[2], "order_id": t[3],
         "status": t[4], "created_at": t[5]}
        for t in conn.execute(
            "SELECT id, subject, category, order_id, status, created_at FROM tickets "
            "WHERE customer_id = %s ORDER BY id DESC", (customer_id,))]
    return {"refunds": refunds, "tickets": tickets}


def save_feedback(conn: psycopg.Connection, customer_id: str, message_id: int, rating: int) -> bool:
    """Thumbs up (1) or down (-1) on one of the customer's own replies; 0 removes it.
    Returns False if the message isn't a reply in one of this customer's conversations."""
    owned = conn.execute(
        "SELECT 1 FROM messages m JOIN conversations c ON c.id = m.conversation_id "
        "WHERE m.id = %s AND c.customer_id = %s AND m.role = 'assistant' AND m.display IS NOT NULL",
        (message_id, customer_id)).fetchone()
    if owned is None:
        return False
    if rating == 0:
        conn.execute("DELETE FROM feedback WHERE message_id = %s", (message_id,))
    else:
        conn.execute(
            "INSERT INTO feedback (message_id, customer_id, rating) VALUES (%s, %s, %s) "
            "ON CONFLICT (message_id) DO UPDATE SET rating = EXCLUDED.rating, created_at = now()",
            (message_id, customer_id, rating))
    return True
