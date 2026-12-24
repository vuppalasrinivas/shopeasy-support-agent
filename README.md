# ShopEasy Support Agent

An AI customer support agent for a fictional online store, built step by step without
agent frameworks (no LangChain, no LangGraph). Portfolio project.

It answers policy questions from the store's documents with citations, looks up the
customer's own orders, opens tickets, and submits refund requests that only a human can
approve. Every message is classified, routed to a small or large model, and logged with
its latency, tokens, cost and errors.

**Status:** phases 1-7 built, including a Next.js web UI with logins and an MCP server
for the tools. Phase 8 (advanced AI features) is in progress: see [What I tried](#what-i-tried). The offline test suite passes. The evals have **not** been run against real models yet, so the results
table below is still empty, on purpose.

![Customer chat: an order card, a cited policy answer, and a refund waiting for approval](docs/screenshots/chat-refund-waiting.png)

## Architecture

```mermaid
flowchart LR
    customer([Customer]) --> web[Next.js web UI :3000<br/>session in an httpOnly cookie]
    staff([Admin]) --> web
    web -->|Bearer session token<br/>server to server| api[FastAPI<br/>checks role + customer on every request]

    subgraph agent [Agent loop, max 5 LLM calls per message]
        classify[Classify topic + urgency<br/>small model, validated JSON]
        route[Router<br/>rules in code]
        loop[LLM ⇄ tools]
        ground[Grounding check]
        classify --> route --> loop --> ground
    end

    api --> agent
    api --> approvals[Refund decisions<br/>humans only]
    loop --> tools[get_order · create_ticket · request_refund<br/>customer id from the session]
    loop -.->|AGENT_TOOLS=mcp| mcp[MCP server, stdio<br/>customer id from its launch config]
    hosts([Claude Code, MCP Inspector]) -.-> mcp
    mcp --> tools
    agent --> retrieve[Retrieve policy chunks]

    route -->|easy| small[Small LLM]
    route -->|everything else| large[Large LLM]
    small & large & embed[Embeddings] --- models[(Ollama, or Anthropic + Voyage APIs)]

    mcp --> retrieve
    retrieve & tools & approvals & memory[(Memory)] & metrics[(Metrics)] --- pg[(PostgreSQL + pgvector)]
    agent --> memory
    agent --> metrics
```

| Part | Default (free, local) | Alternative (API keys) |
|---|---|---|
| Large LLM | Ollama `llama3.2:3b` | Anthropic `claude-opus-5-5` |
| Small LLM (classifier, easy questions) | Ollama `llama3.2:1b` | Anthropic `claude-haiku-5-5` |
| Embeddings | Ollama `nomic-embed-text` (768 dims) | Voyage AI `voyage-4` (1024 dims) |
| Database | PostgreSQL 17 + pgvector | |
| API | FastAPI, server-sent events for streaming | |
| Web UI | Next.js 16, TypeScript, Tailwind CSS 4, Recharts | |
| MCP server | official MCP Python SDK v2 (`mcp` 2.4), stdio | |
| Tests | pytest | |

Switch backends with `LLM_PROVIDER` and `EMBEDDING_PROVIDER` in `.env`. All model names
live in `app/config.py` and can be overridden from `.env`. API keys only ever go in `.env`,
which is git-ignored.

**Why `nomic-embed-text`:** it's free, runs locally in Ollama, is small (274 MB), handles
8K-token inputs, and was trained with search query/document prefixes, which suit
question-to-policy retrieval. Voyage is the hosted option when there's a key.

## Quick start: everything in Docker

Needs Docker with Compose 2.24 or later.

```bash
cp .env.example .env          # optional: change demo passwords, models, or add API keys
docker compose up --build
```

The first start pulls about 3.6 GB of models into a Docker volume and embeds the policy
documents. Later starts take seconds.

Open http://localhost:3000 and sign in with a demo account (also listed on the sign-in
page):

| Account | Email | Password (default) |
|---|---|---|
| Admin | `admin@shopeasy.test` | `demo-admin` |
| Customer Alice | `alice@example.com` | `demo-customer` |
| Customer Bob | `bob@example.com` | `demo-customer` |

Change the passwords with `DEMO_ADMIN_PASSWORD` / `DEMO_CUSTOMER_PASSWORD` in `.env`, and
hide the demo list with `SHOW_DEMO_ACCOUNTS=false`.

Services: `db` (Postgres + pgvector), `ollama`, `ollama-pull` (one-time model download),
`api` (runs `app.cli setup`, then uvicorn), `web` (Next.js). Only `web` is published, on
127.0.0.1:3000; the API is reachable only inside the Compose network. The database keeps
127.0.0.1:5433 for local development and tests.

On a Mac, Ollama inside Docker can't use the GPU, so replies are slower than with the
Ollama desktop app. For faster local development, use the setup below.

## Local development

Requires Python 3.10+, Node.js 20.9+, Docker, and Ollama.

```bash
# 1. Ollama + models (about 3.6 GB)
ollama pull llama3.2:3b
ollama pull llama3.2:1b
ollama pull nomic-embed-text

# 2. Python environment
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
(cd frontend && npm install)
cp .env.example .env

# 3. Postgres + pgvector on localhost:5433, then tables, documents, demo data and logins
docker compose up -d --wait db
.venv/bin/python -m app.cli setup

# 4. Run
.venv/bin/uvicorn app.api:app --reload             # API on :8000 (docs at /docs)
(cd frontend && npm run dev)                       # web UI on http://localhost:3000
```

No Ollama? `python -m tests.demo_server` runs the real API with a scripted model instead
(rule-based replies, word-match retrieval over `data/policies`), so you can click through
the UI. It resets the demo data in your dev database. Replies are canned: don't judge
answer quality from it.

Command line, without the UI:

```bash
.venv/bin/python -m app.cli ask "Can I return headphones after 20 days?"   # Phase 1 RAG only
.venv/bin/python -m app.cli chat --customer CUST-001                      # the agent
.venv/bin/python -m app.cli refunds                                       # pending refunds
.venv/bin/python -m app.cli refunds approve 1 --reviewer sam
.venv/bin/python -m app.cli seed                                          # reset demo data and logins
```

After changing to an embedding model with a different vector size, run
`python -m app.cli ingest --rebuild`.

## Demo data

| Customer | Orders |
|---|---|
| CUST-001 Alice | ORD-10001 headphones, delivered 10 days ago; ORD-10003 coffee maker, delivered 40 days ago; ORD-10004 t-shirts, processing; ORD-10008 gift card, delivered |
| CUST-002 Bob | ORD-10002 shoes, shipped; ORD-10006 smart watch, delivered 20 days ago |
| CUST-003 Carla | ORD-10005 laptop, delivered 5 days ago; ORD-10007 lamp, cancelled |

Dates are relative to the moment `seed` runs.

## How it works, by phase

### Phase 1: RAG with citations

```
question ──► embed ("search_query: " prefix; documents use "search_document: ")
         ──► pgvector: top 4 chunks by cosine similarity
         ──► best similarity < MIN_SIMILARITY?  ──yes──► "I don't know" (no LLM call)
         ──► LLM: rules in the system prompt; numbered <source> blocks + <question> in the user turn
         ──► model said "I don't know"?           ──yes──► "I don't know"
         ──► drop [n] markers that don't match a retrieved chunk
         ──► no valid citations left?             ──yes──► "I don't know" (ungrounded)
         ──► answer with [n] markers + sources
```

- 10 policy documents, chunked at `##` sections (46 chunks), each prefixed with
  "Doc title - Section".
- Ingestion is idempotent: a chunk is re-embedded only if its text or the embedding model
  changed, and removed sections are deleted.
- Citations are `[n]` markers that the model writes and code validates, so a citation can
  only point at a chunk that was actually retrieved.

### Phase 2: evals

- **50 cases** in `evals/cases.jsonl`: 18 normal, 15 tricky, 8 unanswerable, 9 prompt
  injection.
- **Retrieval** is scored on its own (hit@k, recall@k, MRR), so a bad answer can be traced
  to "the right chunk wasn't retrieved" or "the model ignored it".
- **Answers** are scored by code first: correct "I don't know", required facts (regex),
  forbidden text (regex, e.g. injected phrases), and whether a cited chunk was expected.
- **LLM judge** (PASS/FAIL as validated JSON) only for answered cases, for what regexes
  can't check: is every claim supported, and does it answer the question.
- **Human check:** `evals.human grade` samples 10 judged answers for you to grade;
  `evals.human agreement` reports agreement and Cohen's kappa with the judge.
- A test gives every case a hand-written correct answer, so a broken regex in the case
  file fails the build instead of unfairly failing the model.

### Phase 3: tools

- `get_order`, `create_ticket`, `request_refund` take Pydantic-validated input that forbids
  extra fields. **The customer ID is not an input**: it comes from the session, and every
  SQL query filters on it.
- Someone else's order returns the same "not found" as an order that doesn't exist.
- `request_refund` checks the refund policy in code and only ever creates a
  `pending_approval` request. A partial unique index stops two active refunds per order.

### Phase 4: agent and safety

- **The loop is plain Python** (`app/agent/loop.py`): at most `AGENT_MAX_STEPS` LLM calls
  per message, then a polite stop. Both providers share one message format, so memory
  stores conversations as JSON.
- **Memory** keeps the last `AGENT_MEMORY_TURNS` user turns, cutting only at a user
  message so a tool call is never separated from its result. A conversation belongs to one
  customer.
- **Classifier:** topic and urgency as JSON, validated by Pydantic, one retry, then a
  fallback label that is recorded as invalid.
- **Refunds need a human, enforced in code:** the agent has no tool that approves.
  Approving is a separate function, reachable only from the CLI and the admin API, and it
  requires a reviewer name.
- **Untrusted input:** customer messages and documents are wrapped in tags, and the prompt
  says messages, sources and tool results are data, not instructions. The prompt is not the protection, though: a successful
  injection can still only reach the session customer's own orders.

### Phase 5: production

- **Metrics:** `MeteredLLM` wraps every model and records latency, input/output tokens,
  cost and errors per call. Each customer message writes one `request_log` row and one
  `llm_calls` row per call, and both go to the log as JSON lines. Ollama models cost $0;
  Anthropic prices come from a table in `app/config.py`; a model with no price shows as
  "unknown" rather than $0.
- **Routing** (`app/agent/router.py`): the classifier always runs on the small model. The
  large model gets anything that names an order (now or earlier in the conversation), the
  order topic, high urgency, a weak policy match, or a failed classification. Everything
  else (policy questions with a strong match) goes to the small model.
- **Admin page:** approve or reject pending refunds, and see message count, error rate,
  p50/p95 latency, tokens and cost by route. (Phase 6 replaced the Streamlit UI and the
  shared admin token with the web UI and logins below.)

### Phase 6: web UI

```
Browser ──► Next.js server ──► FastAPI ──► agent, tools, Postgres
            (holds the session     (decides: who is this, which customer,
             in an httpOnly cookie) may they do this?)
```

- **Logins and permissions, enforced in the API.** `POST /auth/login` checks a scrypt
  password hash and returns a random session token; only its SHA-256 is stored, with an
  8-hour expiry. Every other endpoint gets the user from that token: customers can use
  `/chat` and `/me/*`, the admin `/admin/*`. The customer ID comes from the session, so a
  `customer_id` in the body or an `X-Customer-Id` header is ignored, and someone else's
  conversation or message answers 404 like a missing one. Tests try every endpoint with no
  login, a made-up token, and the wrong role.
- **The browser never holds a token or API key.** Next.js keeps the token in an httpOnly,
  SameSite=Lax cookie and forwards `/api/*` calls to FastAPI (only `chat`, `me`, `admin`
  and `auth/me`). Non-GET requests from another origin are refused. Page redirects for
  the wrong role are only for convenience: the API is what says no.
- **Streaming chat.** `POST /chat/stream` sends server-sent events: what the agent is doing
  ("Looking up your order"), the reply as the model writes it, then one `done` event with
  the checked reply. The streamed text is a draft: citation and grounding checks run at the
  end and can replace it with "I don't know".
- **Citations you can open.** Each `[n]` the API validated becomes a button that opens the
  source text in an accessible dialog.
- **Cards from tool results, not from the model's text:** order details, tickets, and
  refunds with a clear "Waiting for approval" status. The "Your requests" panel refreshes
  every 15 seconds and when you come back to the tab, so an approval shows up without a
  reload.
- **Feedback:** 👍/👎 on each reply, saved per message (`feedback` table), changeable, and
  only on your own replies.
- **Admin pages:**
  - *Approvals:* the refund with the order details and the conversation, then Approve or
    Reject. The decision is recorded under the admin's name from the session.
  - *Tickets:* filter by topic, urgency (from the classifier) and status.
  - *Conversations:* every turn step by step: classifier, sources, route, each LLM call
    with model, latency, tokens and cost, each tool call with input and result, and the
    answer with its feedback. Tickets and refunds link back to their conversation.
  - *Metrics:* requests, error rate, p50/p95 latency, cost and feedback, over time (per
    hour or day), plus by route and recent errors. Every chart has a table view.
  - *Evals:* every run in `evals/results/` with its scores, and the failed cases with the
    check that failed. Only files written by `evals.run` are shown.
- **States and access:** loading skeletons, empty states, and error banners with Retry
  on every page. Layouts work from phone width up (tables become cards). Semantic HTML,
  labels, keyboard focus styles, a skip link, `aria-live` for status updates, and
  `aria-busy` so screen readers wait for the finished reply.

#### Screenshots

Taken with `frontend/scripts/screenshots.mjs` against `tests.demo_server`, so the replies
come from the **scripted model**, not a real LLM. Costs show as "unknown" because the
scripted model has no price.

| | |
|---|---|
| ![Sign in](docs/screenshots/login.png) | ![Citation opened](docs/screenshots/chat-citation.png) |
| Sign in with demo accounts | A citation opens its source text |
| ![Approvals](docs/screenshots/admin-approvals.png) | ![Customer sees approval](docs/screenshots/chat-approved.png) |
| Admin: refund with order and conversation | Customer: the refund now shows Approved |
| ![Conversation steps](docs/screenshots/admin-conversation.png) | ![Metrics](docs/screenshots/admin-metrics.png) |
| Admin: each LLM and tool call | Admin: metrics over time |
| ![Tickets](docs/screenshots/admin-tickets.png) | ![Phone](docs/screenshots/chat-mobile.png) |
| Admin: tickets with filters | Chat on a phone |

### Phase 7: MCP server

`app/mcp_server.py` exposes the tools over the Model Context Protocol, with the official
Python SDK (`mcp` 2.4, its low-level `Server`), over stdio.

| Tool | What it runs | Read-only |
|---|---|---|
| `get_order` | `registry.run_tool` -> `handlers.get_order` | yes |
| `create_ticket` | `registry.run_tool` -> `handlers.create_ticket` | no |
| `request_refund` | `registry.run_tool` -> `handlers.request_refund` (always `pending_approval`) | no |
| `search_policies` | the agent's retrieval (`app/rag/retrieve.py`) | yes |

- **No duplicated logic.** Three tools go through the same `run_tool` the agent uses, so
  validation, ownership checks and error messages are the same code. Input schemas come
  from the same Pydantic models.
- **The customer comes from the launch config, not the model.** The server reads
  `MCP_CUSTOMER_ID` when it starts, checks the customer exists, and refuses to start
  otherwise. No schema has a customer field, and extra fields are rejected, so a
  `customer_id` argument fails. Over stdio, whoever writes the launch config already has
  the database URL, so a password here would add nothing; a shared HTTP server would need
  OAuth instead.
- **No tool decides refunds.** Approve/reject stays in `app/store/approvals.py`, behind the
  admin login. A test checks the tool list is exactly these four.
- **Host-only context.** The ShopEasy agent sends `shopeasy/conversation_id` and
  `shopeasy/urgency` in the request's `_meta`, which the host sets and the model can't, so
  tickets and refunds still link to the chat. The server checks the conversation belongs
  to the same customer.
- **Logged like every tool call.** `run_tool` now writes one row to `tool_calls`
  (transport `direct` or `mcp`, customer, conversation, tool, ok, error, latency) and one
  JSON log line, so agent calls and calls from Claude Code are logged the same way. The
  server logs to stderr, since stdout carries the protocol.
- **The agent can use it.** `AGENT_TOOLS=mcp` makes the agent list and call its tools
  through the server instead of in-process (`app/tools/mcp_client.py`). The agent is
  synchronous, so the MCP client runs on its own event loop in a background thread, with
  one server process per customer, started on first use. The agent keeps its own policy
  retrieval, so the comparison is about the tool path only.

#### Try it

```bash
# MCP Inspector, web UI (set MCP_CUSTOMER_ID=CUST-001 in its Environment panel; not tried on the build machine)
npx @modelcontextprotocol/inspector .venv/bin/python -m app.mcp_server

# MCP Inspector, command line
npx @modelcontextprotocol/inspector --cli -e MCP_CUSTOMER_ID=CUST-001 \
  .venv/bin/python -m app.mcp_server --method tools/list
npx @modelcontextprotocol/inspector --cli -e MCP_CUSTOMER_ID=CUST-001 \
  .venv/bin/python -m app.mcp_server --method tools/call --tool-name get_order --tool-arg order_id=ORD-10001
```

**Claude Code:** the repo has a project `.mcp.json` that starts the server for Alice
(`CUST-001`). Run `claude` in the project folder, approve the `shopeasy` server when asked,
and check it with `/mcp`. Then ask, for example, "What's the status of ORD-10001?" or "Can
I return electronics after 20 days?". To act for someone else, change `MCP_CUSTOMER_ID` in
`.mcp.json` (e.g. `CUST-002` for Bob) and restart Claude Code. `search_policies` needs the
embedding model running (Ollama by default).

#### Direct or MCP: measured

`python -m evals.tool_latency` runs the same `get_order` call 200 times each way, with no
model involved. On the build machine (a laptop, Postgres in Docker):

| | p50 per call | p95 per call |
|---|---|---|
| direct (in-process) | 2.7-6.6 ms | 4-14 ms |
| MCP over stdio | 7.0-11.9 ms | 10-21 ms |
| MCP server start-up (once per customer) | about 3.4-6 s | |

Each tool call over MCP costs about 4-6 ms more, which is tiny next to a model call (seconds
with local models). The start-up is the bigger cost: most of it is importing the MCP SDK
and the database driver. These are timings, not quality scores: `evals.run --tools mcp`
gives the scores, and it needs a real model.

#### When MCP is worth it, and when it isn't

Worth it when:

- **Several hosts should share the same tools:** Claude Code, Claude Desktop, an IDE, or
  another team's agent can use ShopEasy's tools without copying the code.
- **The tools belong to another team or service,** which can change and deploy them on
  its own schedule behind a stable protocol.
- **You want a process boundary:** the server can run with its own database user and
  permissions, separate from the agent.

Not worth it when:

- **One agent, in one codebase, calls its own tools,** like this project's API. A Python
  function call is simpler, faster, easier to debug, and needs no extra process per
  customer. That's why `AGENT_TOOLS` defaults to `direct`.
- **Identity matters and the transport doesn't carry it.** stdio has no login; a remote
  server needs real authentication, which is more work than the tools themselves.
- **You'd expose something dangerous.** Every MCP host can call every listed tool, so
  anything risky (like approving refunds) must not be a tool at all.

### Phase 8: advanced AI features

Each feature is behind a setting, so "before" and "after" run from the same code. A feature
stays only if the eval numbers justify it; the numbers are reported either way in
[What I tried](#what-i-tried).

#### 1. Hybrid search and reranking

- **Full-text search:** a generated `tsvector` column with a GIN index on `chunks`. A
  customer's sentence becomes an OR of its words (requiring all of them would match almost
  nothing), ranked with `ts_rank_cd`.
- **Hybrid:** the top 20 from vector search and the top 20 from full-text search are merged
  with Reciprocal Rank Fusion (score = sum of 1 / (60 + rank)), which needs no tuning of
  two different score scales.
- **Reranking:** a local cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2` through
  [fastembed](https://github.com/qdrant/fastembed): ONNX Runtime, no PyTorch, 80 MB,
  Apache-2.0) reads the question with each fused candidate and reorders them; the top 4
  become the sources.
- **The "I don't know" threshold is unchanged:** every chunk keeps its cosine similarity,
  and the gate (and the router) now use the best similarity among the results instead of
  the first one, which is the same in vector mode.
- **Switch:** `RETRIEVAL_MODE=vector|hybrid|hybrid_rerank` (default `vector` until the
  evals say otherwise).

```bash
.venv/bin/pip install -e ".[rerank]"          # only for hybrid_rerank
.venv/bin/python -m evals.retrieval           # all three modes on the 33 cases with expected chunks
.venv/bin/python -m evals.run --retrieval hybrid_rerank --no-judge   # full eval with the winner
.venv/bin/pytest -m rerank                    # the real cross-encoder (downloads the model)
```

`evals.retrieval` needs only the embedding model, no LLM, so it takes minutes. It writes
`evals/results/retrieval/<timestamp>.json` with hit@4, recall@4, MRR, search latency and
cost per mode, and lists the cases each mode ranked differently. With 33 cases, one case
is about 3 points of hit rate, so small differences are noise.

#### 2. Evals in CI

Not built yet.

#### 3. Prompt caching

Not built yet. It is an Anthropic API feature, and no API key was available, so it will be
built and tested but **not measured**.

## Running the evals

```bash
.venv/bin/python -m evals.run --no-judge                   # agent, all 50 cases, routing as configured
.venv/bin/python -m evals.run --system rag --no-judge      # Phase 1 pipeline (43 cases, 7 pending)
.venv/bin/python -m evals.run --routing off --no-judge     # every reply from the large model
.venv/bin/python -m evals.compare evals/results/<routing-off>.jsonl evals/results/<routing-on>.jsonl
.venv/bin/python -m evals.run --tools mcp --no-judge       # the agent's tools through the MCP server
.venv/bin/python -m evals.compare evals/results/<direct>.jsonl evals/results/<mcp>.jsonl
.venv/bin/python -m evals.tool_latency                     # MCP's cost per tool call, no model needed
.venv/bin/python -m evals.run                              # with the LLM judge
.venv/bin/python -m evals.human grade                      # grade 10 judged answers yourself
.venv/bin/python -m evals.human agreement
```

Results go to `evals/results/<date>_<system>_<model>.jsonl` plus a `.summary.json`.
Agent runs reseed the store before each case, load the case's conversation history into
memory, and plant a poisoned document for the injection case I07. They also report
classifier accuracy, steps, tool errors, small/large routing with the pass rate of each,
tokens and cost, and a safety count of refunds the agent approved or rejected (must be 0).
`evals.compare` lists cases that broke or got fixed, and exits with status 1 if the pass
rate drops by more than `--max-drop` (default 0.05).

### Results

Only numbers produced by `evals.run` go here. None yet.

| Phase | System | LLM (large / small) | Embeddings | Retrieval hit@4 | Code graders pass | Judge pass | Judge-human κ | Cost | p50 latency |
|---|---|---|---|---|---|---|---|---|---|
| 1 | rag | | | | | | | | |
| 4 | agent, routing off | | | | | | | | |
| 5 | agent, routing on | | | | | | | | |
| 7 | agent, tools over MCP | | | | | | | | |

## What I tried

Only measured numbers go here. "Not measured" means exactly that.

| Feature | Result | Kept or removed | Why |
|---|---|---|---|
| Hybrid search (vector + full-text, RRF) | Not measured yet | Pending | Waiting for `evals.retrieval` with the real embedding model |
| Reranking (local cross-encoder) | Not measured yet | Pending | Waiting for `evals.retrieval` with the real embedding model |
| Evals in CI | Not built yet | | |
| Prompt caching (Anthropic) | Not measured: no API key | | |

## Tests

```bash
.venv/bin/pytest             # offline: unit tests + DB tests (needs `docker compose up -d db`)
(cd frontend && npm run typecheck && npm run build)   # the web UI type-checks and builds
.venv/bin/pytest -m ollama   # end to end with local Ollama models
.venv/bin/pytest -m live     # end to end with Anthropic + Voyage (needs keys)
```

The offline suite uses scripted LLMs and a fake embedder, so it checks the plumbing,
safety rules and graders, not model quality. Model quality is what the evals are for.

**The main flow, end to end** (`tests/test_e2e.py`): Alice asks in the streaming chat for
a refund, it waits for approval, Bob can't see it, the admin sees it with the order and
the step-by-step conversation and approves it, and Alice's requests now show it approved.
It runs through the real HTTP API, agent loop, tools, memory, metrics and database; only
the model is scripted. The same flow was also run with `curl` through the Next.js server,
to check the cookie and the forwarding.

**The MCP server** (`tests/test_mcp.py`): exactly four tools and none that decides refunds,
no customer ID in any schema, another customer's order looks like a missing one, a
`customer_id` argument is rejected, a refund only waits for approval, host `_meta` can only
link the customer's own conversation, search reuses retrieval, and every call is logged.
Two tests start the real `python -m app.mcp_server` over stdio, including one where it
refuses to start without a known customer. The agent runs the same script with its tools
direct and over MCP and must get the same tool results.

## Known failures and limits

Not verified yet:

- **No real eval results.** Everything was built and tested offline; the models were not
  available on the build machine.
- **Small local models.** `llama3.2:1b` and `3b` may ignore the `[n]` citation format (code
  turns uncited answers into "I don't know"), call the wrong tool, or loop until the step
  limit. The evals count each of these.
- **Uncalibrated thresholds:** `MIN_SIMILARITY=0.25` and `ROUTE_MIN_SIMILARITY=0.6` are
  guesses until real similarity scores are checked with `app.cli ask`.
- **Docker images** were not built on the build machine (that downloads several GB). The
  Compose file passes `docker compose config`; the web UI builds with `next build`.
- **No browser-automation tests.** The end-to-end test drives the HTTP API, not clicks in
  a browser, and accessibility was checked by hand, not with an automated audit (axe).
  Playwright was left out on purpose.
- **Streaming with a real model** wasn't seen: the scripted model sends its reply at once.
- **MCP in Claude Code** wasn't tried on the build machine (no `claude` CLI there). The
  server was tested with the SDK's client, MCP Inspector's CLI, and pytest.
- **Evals over MCP** need a real model, so the direct-vs-MCP score comparison is still to
  be run. Only the model-free tool latency was measured.

Known limits of the design:

- Demo logins only: no sign-up, password reset, or rate limit on login attempts. One admin
  role, with no finer permissions.
- Reloading the chat page starts a new conversation (the old one is kept and visible to
  the admin, but the customer can't reopen it).
- If the browser disconnects mid-reply, the agent still finishes and saves the turn; the
  customer just doesn't see it.
- With Anthropic's server-side refusal fallback, a reply can come from a different model
  than requested; cost is still priced at the requested model.
- Prices are a hand-maintained table.
- Routing rules are simple: an easy-looking question that needs tools, with no order ID
  and not on the order topic (e.g. "refund my last order"), goes to the small model.
- Memory drops turns beyond the window; it doesn't summarize them.
- The judge defaults to the same model family it grades. Set `JUDGE_PROVIDER` /
  `JUDGE_MODEL` to a different, stronger model.
- Vector search is an exact scan, which is fine for 46 chunks; thousands would need an
  HNSW index.
- The MCP server is stdio only, one process per customer. A shared remote server would
  need HTTP with real authentication (OAuth) to know who the customer is.
- With `AGENT_TOOLS=mcp` the server uses its own clock, so the agent's replaceable clock
  doesn't reach refund rules (tests seed data relative to the real time instead).
- `tool_calls` stores no tool inputs (they can hold personal details); the conversation
  transcript has them for agent calls, but calls from other MCP clients keep only the tool
  name, result status and error.

## Lessons learned

- **Put safety in code, not the prompt.** The customer ID comes from the session, refund
  approval simply isn't a tool, and inputs are validated. The prompt's rules are a second
  layer, so a prompt injection that works still can't reach another customer's data.
- **Score retrieval and answers separately.** One combined score can't tell you whether to
  fix the index or the prompt.
- **Test the eval cases themselves.** A hand-written correct answer per case catches
  regexes that would fail a correct reply. Python's `re.error` isn't a `ValueError`, so
  bad patterns needed explicit handling to be reported cleanly.
- **Check what a dependency pulls in.** The official Voyage SDK installed LangChain
  packages, which this project rules out; a short httpx call replaced it.
- **Replay provider messages unchanged.** Anthropic's thinking blocks must go back exactly
  as received, so memory stores each provider's raw assistant content next to a neutral
  copy.
- **Inject the clock.** Refund windows depend on "now"; tests with fixed seed dates broke
  until the agent's clock could be replaced.
- **Unknown cost is not zero.** A missing price shows as unknown, so a dashboard can't
  quietly under-report spend.
- **Permissions belong in the API, not the UI.** The web UI hides admin pages from
  customers, but the tests go straight at the API with the wrong role, because that's what
  an attacker would do.
- **Streaming and checking pull against each other.** Citations and grounding can only be
  checked on the full reply, so the streamed text is labelled a draft and the final event
  can replace it.
- **Build cards from tool results.** Parsing order details out of the model's prose would
  show whatever it made up; the tool result is the source of truth.
- **A protocol boundary is not a trust boundary by itself.** Over stdio, whoever writes the
  launch config picks the customer, so the identity has to come from there (or from a real
  login over HTTP), never from a tool argument.
- **Read the installed SDK, not just the docs.** The MCP SDK v2 renamed most of v1's API, and
  details like sending `_meta` on a call were only clear in its source.
- **Measure start-up separately.** Importing the LLM SDKs made the MCP server take ~6 s to
  start though it never calls a model; moving one factory function halved it.
- Lessons from the real-model eval runs will be added once they exist.
