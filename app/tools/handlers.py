"""The three tools. Every query is scoped to the session's customer.

An order that belongs to someone else raises exactly the same "not found" error as an
order that doesn't exist, so the tools can't be used to discover other customers' orders.
"""

from datetime import datetime

import psycopg

from app.tools.schemas import (
    CreateTicketInput,
    GetOrderInput,
    RequestRefundInput,
    SessionContext,
    ToolError,
)

# Mirrors data/policies/refunds.md. If the policy changes, change both (and the evals).
REFUND_WINDOW_DAYS = 30
ELECTRONICS_REFUND_WINDOW_DAYS = 15
NON_REFUNDABLE_CATEGORIES = {"gift_card", "final_sale", "perishable", "personalized"}


def dollars(cents: int) -> str:
    return f"{cents / 100:.2f}"


def _owned_order(conn: psycopg.Connection, ctx: SessionContext, order_id: str) -> dict:
    row = conn.execute(
        "SELECT id, status, placed_at, shipped_at, delivered_at, shipping_cents, tracking_number "
        "FROM orders WHERE id = %s AND customer_id = %s",
        (order_id, ctx.customer_id),
    ).fetchone()
    if row is None:
        raise ToolError(f"Order {order_id} was not found for this customer.")
    keys = ["order_id", "status", "placed_at", "shipped_at", "delivered_at", "shipping_cents",
            "tracking_number"]
    order = dict(zip(keys, row))
    order["items"] = [
        dict(zip(["name", "category", "quantity", "unit_price_cents"], item))
        for item in conn.execute(
            "SELECT name, category, quantity, unit_price_cents FROM order_items "
            "WHERE order_id = %s ORDER BY id",
            (order_id,),
        )
    ]
    order["items_cents"] = sum(i["quantity"] * i["unit_price_cents"] for i in order["items"])
    return order


def get_order(conn: psycopg.Connection, ctx: SessionContext, inp: GetOrderInput) -> dict:
    o = _owned_order(conn, ctx, inp.order_id)

    def day(ts):
        return ts.date().isoformat() if ts else None

    return {
        "order_id": o["order_id"],
        "status": o["status"],
        "placed_on": day(o["placed_at"]),
        "shipped_on": day(o["shipped_at"]),
        "delivered_on": day(o["delivered_at"]),
        "tracking_number": o["tracking_number"],
        "items": [{"name": i["name"], "quantity": i["quantity"],
                   "unit_price": dollars(i["unit_price_cents"])} for i in o["items"]],
        "items_total": dollars(o["items_cents"]),
        "shipping": dollars(o["shipping_cents"]),
        "order_total": dollars(o["items_cents"] + o["shipping_cents"]),
        "currency": "USD",
    }


def create_ticket(conn: psycopg.Connection, ctx: SessionContext, inp: CreateTicketInput) -> dict:
    if inp.order_id:
        _owned_order(conn, ctx, inp.order_id)  # can't attach a ticket to someone else's order
    ticket_id = conn.execute(
        "INSERT INTO tickets (customer_id, order_id, category, subject, description, urgency, conversation_id) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (ctx.customer_id, inp.order_id, inp.category, inp.subject, inp.description, ctx.urgency,
         ctx.conversation_id),
    ).fetchone()[0]
    return {"ticket_id": f"TKT-{ticket_id:06d}", "status": "open", "category": inp.category, "subject": inp.subject}


def request_refund(conn: psycopg.Connection, ctx: SessionContext, inp: RequestRefundInput,
                   now: datetime) -> dict:
    """Creates a refund request that waits for a human. It never approves or pays anything."""
    o = _owned_order(conn, ctx, inp.order_id)

    if o["status"] != "delivered":
        raise ToolError(f"Order {inp.order_id} has not been delivered (status: {o['status']}). "
                        "Refunds can be requested after delivery.")

    blocked = sorted({i["name"] for i in o["items"] if i["category"] in NON_REFUNDABLE_CATEGORIES})
    if blocked:
        raise ToolError(f"These items cannot be refunded under the refund policy: {', '.join(blocked)}.")

    has_electronics = any(i["category"] == "electronics" for i in o["items"])
    window = ELECTRONICS_REFUND_WINDOW_DAYS if has_electronics else REFUND_WINDOW_DAYS
    days = (now - o["delivered_at"]).days
    if days > window:
        raise ToolError(f"Order {inp.order_id} was delivered {days} days ago, outside the "
                        f"{window}-day refund window.")

    # Original shipping is not refunded by default (refund policy), so the cap is the items total.
    amount = inp.amount_cents or o["items_cents"]
    if amount > o["items_cents"]:
        raise ToolError(f"The refund can't be more than the items total of ${dollars(o['items_cents'])}.")

    try:
        refund_id = conn.execute(
            "INSERT INTO refund_requests (order_id, customer_id, amount_cents, reason, conversation_id) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (inp.order_id, ctx.customer_id, amount, inp.reason, ctx.conversation_id),
        ).fetchone()[0]
    except psycopg.errors.UniqueViolation:
        raise ToolError(f"A refund request for order {inp.order_id} already exists.") from None

    return {
        "refund_request_id": f"RFD-{refund_id:06d}",
        "order_id": inp.order_id,
        "status": "pending_approval",
        "amount": dollars(amount),
        "note": "A ShopEasy team member must approve this refund before any money is returned.",
    }
