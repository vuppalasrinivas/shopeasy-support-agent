"""Deterministic fake store data.

Dates are relative to `now`, so the refund-window cases stay true whenever you seed:
ORD-10001 is always 10 days after delivery, ORD-10003 always 40 days, and so on.
Re-seeding resets all store tables, including tickets, refund requests, conversations and
logins: call app.auth.seed_users afterwards to recreate the demo logins.
"""

from datetime import datetime, timedelta, timezone

import psycopg

CUSTOMERS = [
    ("CUST-001", "Alice Chen", "alice@example.com"),
    ("CUST-002", "Bob Kumar", "bob@example.com"),
    ("CUST-003", "Carla Diaz", "carla@example.com"),
]

# (order_id, customer_id, status, days since placed / shipped / delivered, shipping cents, items)
# items: (sku, name, category, quantity, unit price cents)
ORDERS = [
    ("ORD-10001", "CUST-001", "delivered", (14, 13, 10), 0,
     [("HP-200", "Wireless Headphones", "electronics", 1, 7999)]),
    ("ORD-10002", "CUST-002", "shipped", (3, 2, None), 499,
     [("RS-41", "Running Shoes", "apparel", 1, 5999), ("SK-3", "Sport Socks", "apparel", 2, 999)]),
    ("ORD-10003", "CUST-001", "delivered", (45, 44, 40), 499,
     [("CM-1", "Coffee Maker", "home", 1, 4999)]),
    ("ORD-10004", "CUST-001", "processing", (0, None, None), 499,
     [("TS-M", "Cotton T-Shirt", "apparel", 2, 1999)]),
    ("ORD-10005", "CUST-003", "delivered", (8, 7, 5), 0,
     [("LT-14", "14-inch Laptop", "electronics", 1, 89900)]),
    ("ORD-10006", "CUST-002", "delivered", (24, 23, 20), 0,
     [("SW-2", "Smart Watch", "electronics", 1, 19900)]),
    ("ORD-10007", "CUST-003", "cancelled", (8, None, None), 499,
     [("DL-5", "Desk Lamp", "home", 1, 2999)]),
    ("ORD-10008", "CUST-001", "delivered", (5, 5, 3), 0,
     [("GC-50", "ShopEasy Gift Card", "gift_card", 1, 5000)]),
]


def seed(conn: psycopg.Connection, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)

    def ago(days):
        return None if days is None else now - timedelta(days=days)

    with conn.transaction():
        conn.execute("TRUNCATE sessions, users, feedback, messages, conversations, refund_requests, "
                     "tickets, order_items, orders, customers RESTART IDENTITY")
        for cid, name, email in CUSTOMERS:
            conn.execute("INSERT INTO customers (id, name, email) VALUES (%s, %s, %s)", (cid, name, email))
        for oid, cid, status, (placed, shipped, delivered), shipping, items in ORDERS:
            tracking = f"1Z{oid[-5:]}SE" if shipped is not None else None
            conn.execute(
                "INSERT INTO orders (id, customer_id, status, placed_at, shipped_at, delivered_at, "
                "shipping_cents, tracking_number) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (oid, cid, status, ago(placed), ago(shipped), ago(delivered), shipping, tracking),
            )
            for sku, item_name, category, qty, price in items:
                conn.execute(
                    "INSERT INTO order_items (order_id, sku, name, category, quantity, unit_price_cents) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    (oid, sku, item_name, category, qty, price),
                )
    return {"customers": len(CUSTOMERS), "orders": len(ORDERS)}
