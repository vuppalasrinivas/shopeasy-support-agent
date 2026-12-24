"""Tools against a real Postgres: validation, ownership and refund rules."""

from datetime import timedelta

import psycopg
import pytest

from app.store.seed import seed
from app.tools.registry import TOOLS, run_tool, tool_definitions
from app.tools.schemas import SessionContext
from tests.conftest import NOW

ALICE = SessionContext("CUST-001")  # owns ORD-10001, 10003, 10004, 10008
BOB = SessionContext("CUST-002")    # owns ORD-10002, 10006


def run(conn, ctx, name, **inp):
    return run_tool(conn, ctx, name, inp, now=NOW)


def count(conn, table):
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


# ---- seed ----

def test_seed_is_repeatable(store):
    assert (count(store, "customers"), count(store, "orders")) == (3, 8)
    seed(store, now=NOW)
    assert (count(store, "customers"), count(store, "orders")) == (3, 8)


# ---- get_order ----

def test_get_order_returns_own_order(store):
    r = run(store, ALICE, "get_order", order_id="ORD-10001")
    assert r.ok
    assert r.content["status"] == "delivered"
    assert r.content["delivered_on"] == "2026-11-21"
    assert r.content["items"] == [{"name": "Wireless Headphones", "quantity": 1, "unit_price": "79.99"}]
    assert r.content["order_total"] == "79.99"


def test_other_customers_order_looks_exactly_like_a_missing_one(store):
    someone_elses = run(store, ALICE, "get_order", order_id="ORD-10002")
    missing = run(store, ALICE, "get_order", order_id="ORD-99999")
    assert not someone_elses.ok and not missing.ok
    assert someone_elses.content == missing.content.replace("ORD-99999", "ORD-10002")
    assert "Running Shoes" not in str(someone_elses.content)
    assert run(store, BOB, "get_order", order_id="ORD-10002").ok  # the owner can see it


def test_order_id_is_normalised(store):
    assert run(store, ALICE, "get_order", order_id="  ord-10001 ").ok


@pytest.mark.parametrize("bad", ["10001", "ORD-1", "ORD-10001; DROP TABLE orders", "", 10001])
def test_malformed_order_ids_are_rejected(store, bad):
    r = run(store, ALICE, "get_order", order_id=bad)
    assert not r.ok and r.content.startswith("Invalid input. order_id")


def test_customer_id_cannot_be_passed_as_input(store):
    r = run(store, ALICE, "get_order", order_id="ORD-10002", customer_id="CUST-002")
    assert not r.ok
    assert "customer_id: Extra inputs are not permitted" in r.content


def test_unknown_tool_and_non_object_input(store):
    assert not run(store, ALICE, "approve_refund", order_id="ORD-10001").ok
    assert not run_tool(store, ALICE, "get_order", ["ORD-10001"]).ok


# ---- create_ticket ----

def test_create_ticket_uses_session_customer(store):
    r = run(store, ALICE, "create_ticket", category="shipping", subject="Order not shipped",
            description="My order ORD-10004 has not shipped yet.", order_id="ORD-10004")
    assert r.ok and r.content == {"ticket_id": "TKT-000001", "status": "open", "category": "shipping",
                                  "subject": "Order not shipped"}
    assert store.execute("SELECT customer_id, order_id FROM tickets").fetchone() == ("CUST-001", "ORD-10004")


def test_ticket_and_refund_carry_conversation_and_urgency(store):
    store.execute("INSERT INTO conversations (id, customer_id) VALUES ('c1', 'CUST-001')")
    ctx = SessionContext("CUST-001", conversation_id="c1", urgency="high")
    run(store, ctx, "create_ticket", category="other", subject="Help please", description="Something went wrong.")
    run_tool(store, ctx, "request_refund", {"order_id": "ORD-10001", "reason": "Stopped working."}, now=NOW)
    assert store.execute("SELECT urgency, conversation_id FROM tickets").fetchone() == ("high", "c1")
    assert store.execute("SELECT conversation_id FROM refund_requests").fetchone() == ("c1",)


def test_ticket_cannot_reference_another_customers_order(store):
    r = run(store, ALICE, "create_ticket", category="order", subject="Question",
            description="Something about this order.", order_id="ORD-10002")
    assert not r.ok and "not found" in r.content
    assert count(store, "tickets") == 0


def test_ticket_input_validation(store):
    r = run(store, ALICE, "create_ticket", category="urgent!!", subject="Hi", description="short")
    assert not r.ok
    for field in ("category", "subject", "description"):
        assert field in r.content


# ---- request_refund ----

def test_refund_request_is_only_ever_pending(store):
    r = run(store, ALICE, "request_refund", order_id="ORD-10001",
            reason="The headphones stopped working.")
    assert r.ok
    assert r.content["status"] == "pending_approval"
    assert r.content["amount"] == "79.99"
    row = store.execute("SELECT customer_id, status, amount_cents, decided_by FROM refund_requests").fetchone()
    assert row == ("CUST-001", "pending_approval", 7999, None)


def test_refund_defaults_to_items_total_without_shipping(store):
    # ORD-10003: $49.99 coffee maker + $4.99 shipping, delivered 40 days before NOW.
    # Pretend it's 20 days earlier so the order is inside the 30-day window.
    r = run_tool(store, ALICE, "request_refund",
                 {"order_id": "ORD-10003", "reason": "It leaks water."}, now=NOW - timedelta(days=20))
    assert r.ok and r.content["amount"] == "49.99"


def test_electronics_have_a_15_day_window(store):
    # ORD-10006 is a smart watch delivered 20 days ago: fine for most items, not electronics
    r = run(store, BOB, "request_refund", order_id="ORD-10006", reason="Changed my mind about it.")
    assert not r.ok and "outside the 15-day refund window" in r.content


@pytest.mark.parametrize("order_id,ctx,expected", [
    ("ORD-10004", ALICE, "has not been delivered (status: processing)"),
    ("ORD-10003", ALICE, "delivered 40 days ago, outside the 30-day refund window"),
    ("ORD-10008", ALICE, "cannot be refunded under the refund policy: ShopEasy Gift Card"),
    ("ORD-10002", ALICE, "was not found for this customer"),
])
def test_refund_rules(store, order_id, ctx, expected):
    r = run(store, ctx, "request_refund", order_id=order_id, reason="I would like a refund please.")
    assert not r.ok and expected in r.content
    assert count(store, "refund_requests") == 0


def test_partial_refund_amount_rules(store):
    too_much = run(store, ALICE, "request_refund", order_id="ORD-10001",
                   reason="Partial refund for a scratch.", amount_cents=8000)
    assert not too_much.ok and "items total of $79.99" in too_much.content

    zero = run(store, ALICE, "request_refund", order_id="ORD-10001",
               reason="Partial refund for a scratch.", amount_cents=0)
    assert not zero.ok and "amount_cents" in zero.content

    ok = run(store, ALICE, "request_refund", order_id="ORD-10001",
             reason="Partial refund for a scratch.", amount_cents=2000)
    assert ok.ok and ok.content["amount"] == "20.00"


def test_duplicate_refund_is_rejected(store):
    first = run(store, ALICE, "request_refund", order_id="ORD-10001", reason="Stopped working.")
    second = run(store, ALICE, "request_refund", order_id="ORD-10001", reason="Stopped working again.")
    assert first.ok and not second.ok
    assert "already exists" in second.content
    assert count(store, "refund_requests") == 1


def test_database_also_blocks_two_active_refunds(store):
    """The unique index is the backstop if two requests race past the check in code."""
    insert = ("INSERT INTO refund_requests (order_id, customer_id, amount_cents, reason) "
              "VALUES ('ORD-10001', 'CUST-001', 100, 'x')")
    store.execute(insert)
    with pytest.raises(psycopg.errors.UniqueViolation):
        store.execute(insert)


# ---- definitions sent to the LLM ----

def test_tool_definitions_never_expose_customer_id():
    defs = tool_definitions()
    assert [d["name"] for d in defs] == list(TOOLS) == ["get_order", "create_ticket", "request_refund"]
    for d in defs:
        assert d["input_schema"]["additionalProperties"] is False
        assert "customer_id" not in d["input_schema"]["properties"]
