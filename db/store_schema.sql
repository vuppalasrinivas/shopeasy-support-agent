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

-- Phase 6: logins, feedback, and links the admin pages need.
CREATE TABLE IF NOT EXISTS users (
    id            BIGSERIAL PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('customer', 'admin')),
    customer_id   TEXT REFERENCES customers(id),         -- set for customers only
    password_hash TEXT NOT NULL,
    CHECK ((role = 'customer') = (customer_id IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,                          -- sha256 of the token; the token itself is never stored
    user_id    BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    message_id  BIGINT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,  -- an assistant reply
    customer_id TEXT NOT NULL,
    rating      SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Set by the agent from the session and the classifier, never by the model.
ALTER TABLE tickets ADD COLUMN IF NOT EXISTS urgency TEXT;
ALTER TABLE tickets ADD COLUMN IF NOT EXISTS conversation_id TEXT REFERENCES conversations(id);
ALTER TABLE refund_requests ADD COLUMN IF NOT EXISTS conversation_id TEXT REFERENCES conversations(id);
-- Links each logged request to the customer message it answered (the conversation view).
ALTER TABLE request_log ADD COLUMN IF NOT EXISTS message_id BIGINT;
ALTER TABLE request_log ADD COLUMN IF NOT EXISTS route_reason TEXT;

-- Phase 7: every tool call, whether the agent ran it directly or any client called it over
-- MCP. Inputs are not stored (they can hold personal details); the conversation has them.
CREATE TABLE IF NOT EXISTS tool_calls (
    id              BIGSERIAL PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    transport       TEXT NOT NULL CHECK (transport IN ('direct', 'mcp')),
    customer_id     TEXT NOT NULL,
    conversation_id TEXT,                                 -- no FK: a log outlives reseeds
    tool            TEXT NOT NULL,
    ok              BOOLEAN NOT NULL,
    error           TEXT,
    latency_ms      INTEGER NOT NULL
);
