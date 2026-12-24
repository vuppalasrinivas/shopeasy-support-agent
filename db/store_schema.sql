-- Fake store data for the support agent's tools (Phase 3).

CREATE TABLE IF NOT EXISTS customers (
    id         TEXT PRIMARY KEY,                       -- e.g. CUST-001
    name       TEXT NOT NULL,
    email      TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS orders (
    id              TEXT PRIMARY KEY,                  -- e.g. ORD-10001
    customer_id     TEXT NOT NULL REFERENCES customers(id),
    status          TEXT NOT NULL CHECK (status IN ('processing', 'shipped', 'delivered', 'cancelled')),
    placed_at       TIMESTAMPTZ NOT NULL,
    shipped_at      TIMESTAMPTZ,
    delivered_at    TIMESTAMPTZ,
    shipping_cents  INTEGER NOT NULL DEFAULT 0 CHECK (shipping_cents >= 0),
    tracking_number TEXT
);
CREATE INDEX IF NOT EXISTS orders_customer_idx ON orders (customer_id);

CREATE TABLE IF NOT EXISTS order_items (
    id               BIGSERIAL PRIMARY KEY,
    order_id         TEXT NOT NULL REFERENCES orders(id),
    sku              TEXT NOT NULL,
    name             TEXT NOT NULL,
    category         TEXT NOT NULL,                    -- electronics, apparel, home, gift_card, ...
    quantity         INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents >= 0)
);

CREATE TABLE IF NOT EXISTS tickets (
    id          BIGSERIAL PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    order_id    TEXT REFERENCES orders(id),
    category    TEXT NOT NULL,
    subject     TEXT NOT NULL,
    description TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS refund_requests (
    id           BIGSERIAL PRIMARY KEY,
    order_id     TEXT NOT NULL REFERENCES orders(id),
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    reason       TEXT NOT NULL,
    -- The agent can only create 'pending_approval'. A human decides (Phase 4/5).
    status       TEXT NOT NULL DEFAULT 'pending_approval'
                 CHECK (status IN ('pending_approval', 'approved', 'rejected')),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at   TIMESTAMPTZ,
    decided_by   TEXT
);
-- At most one pending or approved refund per order, enforced by the database even if two
-- requests race past the check in code.
CREATE UNIQUE INDEX IF NOT EXISTS one_active_refund_per_order
    ON refund_requests (order_id) WHERE status IN ('pending_approval', 'approved');

-- Conversation memory (Phase 4). Messages are stored exactly as sent to the LLM, so a
-- conversation replays identically on the next turn.
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,                       -- random UUID
    customer_id TEXT NOT NULL REFERENCES customers(id),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content         JSONB NOT NULL,                     -- provider-neutral message (app/llm.py)
    display         TEXT,                               -- what the customer saw / typed
    classification  JSONB,                              -- topic + urgency, on user messages
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_conversation_idx ON messages (conversation_id, id);

-- Phase 5: one row per customer message, and one per LLM call it made.
-- Not truncated by `seed`, so metrics survive a store reset.
CREATE TABLE IF NOT EXISTS request_log (
    id              BIGSERIAL PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    customer_id     TEXT NOT NULL,
    conversation_id TEXT,
    route           TEXT,                               -- small | large
    model           TEXT,                               -- model that wrote the reply
    outcome         TEXT,                               -- answered, idk_*, step_limit, refused, error
    latency_ms      INTEGER NOT NULL,
    input_tokens    INTEGER NOT NULL,
    output_tokens   INTEGER NOT NULL,
    cost_usd        NUMERIC(12, 6),                     -- NULL when a model has no known price
    error           TEXT
);
CREATE INDEX IF NOT EXISTS request_log_created_idx ON request_log (created_at);

CREATE TABLE IF NOT EXISTS llm_calls (
    id            BIGSERIAL PRIMARY KEY,
    request_id    BIGINT NOT NULL REFERENCES request_log(id) ON DELETE CASCADE,
    kind          TEXT NOT NULL,                        -- complete (classifier) | chat (agent step)
    tier          TEXT NOT NULL,                        -- small | large
    provider      TEXT NOT NULL,
    model         TEXT NOT NULL,
    latency_ms    INTEGER NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd      NUMERIC(12, 6),
    error         TEXT
);
