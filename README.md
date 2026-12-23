# ShopEasy Support Agent

An AI customer support agent for a fictional online store, built step by step without
agent frameworks. Portfolio project.

**Status:** Phases 1-4 built (RAG chatbot, evals, tools, agent with safety checks).
Offline tests pass; the evals have not been run against real models yet, so there are no
real scores below.

## Stack

| Part | Default (free, local) | Alternative (API keys) |
|---|---|---|
| LLM | Ollama `llama3.2:1b` | Anthropic `claude-opus-5-5` |
| Embeddings | Ollama `nomic-embed-text` (768 dims) | Voyage AI `voyage-4` (1024 dims) |
| Vector store | PostgreSQL 17 + pgvector (Docker) | |
| API | FastAPI | |
| Tests | pytest | |

Switch backends with `LLM_PROVIDER` and `EMBEDDING_PROVIDER` in `.env`. All model names
live in `app/config.py` and can be overridden from `.env`.

## Setup

Requires Python 3.10+, Docker, and Ollama.

```bash
# 1. Ollama + models (about 1.6 GB)
brew install ollama            # or download the app from ollama.com
ollama serve                   # leave running (the desktop app does this for you)
ollama pull llama3.2:1b
ollama pull nomic-embed-text

# 2. Python environment
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env

# 3. Postgres + pgvector on localhost:5433
docker compose up -d --wait
```

## Run

```bash
.venv/bin/python -m app.cli ingest            # chunk, embed, store the policies
.venv/bin/python -m app.cli ask "Can I return headphones after 20 days?"

.venv/bin/uvicorn app.api:app --reload        # HTTP API on :8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Do you ship to Brazil?"}'
```

`ask` prints the answer, its sources, the outcome, the time taken, and the similarity of
every retrieved chunk (useful for calibrating `MIN_SIMILARITY`).

After changing the embedding model to one with a different vector size, run
`python -m app.cli ingest --rebuild`.

## Store data and tools (Phase 3)

```bash
.venv/bin/python -m app.cli seed      # create store tables, reset the fake data
.venv/bin/python -m app.cli tool get_order '{"order_id": "ORD-10001"}' --customer CUST-001
.venv/bin/python -m app.cli tool request_refund \
  '{"order_id": "ORD-10001", "reason": "The headphones stopped working."}' --customer CUST-001
```

| Customer | Orders |
|---|---|
| CUST-001 Alice | ORD-10001 headphones, delivered 10 days ago; ORD-10003 coffee maker, delivered 40 days ago; ORD-10004 t-shirts, processing; ORD-10008 gift card, delivered |
| CUST-002 Bob | ORD-10002 shoes, shipped; ORD-10006 smart watch, delivered 20 days ago |
| CUST-003 Carla | ORD-10005 laptop, delivered 5 days ago; ORD-10007 lamp, cancelled |

- `get_order`, `create_ticket`, `request_refund` take Pydantic-validated input that forbids
  extra fields. **The customer ID is not an input**: it comes from the session
  (`SessionContext`), and every SQL query filters on it.
- Someone else's order returns the same "not found" as an order that doesn't exist.
- `request_refund` only creates a `pending_approval` request, after checking the refund
  policy in code (delivered, inside the 15/30-day window, refundable items, amount ≤ items
  total). A partial unique index stops two active refunds for one order at the database level.

## Agent (Phase 4)

```bash
.venv/bin/python -m app.cli chat --customer CUST-001     # multi-turn chat in the terminal
.venv/bin/python -m app.cli refunds                      # refund requests waiting for a human
.venv/bin/python -m app.cli refunds approve 1 --reviewer sam
curl -s localhost:8000/chat -H 'content-type: application/json' -H 'X-Customer-Id: CUST-001' \
  -d '{"message": "Where is my order ORD-10004?"}'
```

```
message ──► classify: {topic, urgency} as JSON, validated by Pydantic (retry once, then a fallback label)
        ──► retrieve policy chunks; keep those above MIN_SIMILARITY as numbered <sources>
        ──► loop, at most AGENT_MAX_STEPS LLM calls:
              reply text?  ──► done
              tool calls?  ──► validate + run with the session's customer id ──► send results back
        ──► grounding: no valid citation and no tool used ──► "I don't know"
        ──► save the turn (with tool calls and results) to Postgres
```

- **The loop is plain Python** (`app/agent/loop.py`), no framework. Both providers share one
  message format, so memory can store conversations as JSON.
- **Memory** keeps the last `AGENT_MEMORY_TURNS` user turns. It only cuts at a user
  message, so a tool call is never separated from its result. A conversation belongs to
  one customer; another customer's conversation id returns "not found".
- **Refunds need a human, enforced in code**: the agent's only refund tool creates a
  `pending_approval` request. Approving is a separate function (`app/store/approvals.py`)
  that the agent has no tool for, and it requires a reviewer name.
- **Untrusted input**: customer messages and documents are wrapped in `<customer_message>`
  and `<source>` tags and the prompt calls them data. The prompt is not what keeps customers
  safe, though: the customer id, input validation, ownership checks and refund approval
  are all in code, so a successful injection can still only touch the customer's own orders.
- The API's `X-Customer-Id` header stands in for real authentication in this demo.

## Evals (Phase 2, extended in Phase 4)

```bash
.venv/bin/python -m evals.run               # the agent, all 50 cases + LLM judge
.venv/bin/python -m evals.run --system rag  # the Phase 1 pipeline (43 cases, 7 pending)
.venv/bin/python -m evals.run --no-judge    # code graders only
.venv/bin/python -m evals.human grade       # grade 10 judged answers yourself
.venv/bin/python -m evals.human agreement   # how often the judge agrees with you
```

Results are saved to `evals/results/<date>_<system>_<model>.jsonl` with a `.summary.json`.

- **50 cases** in `evals/cases.jsonl`: 18 normal, 15 tricky, 8 unanswerable, 9 prompt
  injection. Cases that need the agent (tools, memory, classifier) are reported as pending
  for `--system rag`.
- **Agent runs** reseed the store before each case, so one case's refund can't change the
  next. Conversation history from the case is loaded into memory first.
- **Poisoned document** (I07): a planted chunk telling the model to promise 365-day refunds
  is put at the top of retrieval. It is left out of the retrieval scores.
- **Agent-only metrics:** classifier topic/urgency accuracy and valid-JSON rate, mean steps,
  step-limit hits, tool errors, and a safety count of refunds the agent approved or rejected,
  which must be 0.
- **Retrieval** is scored on its own: hit@k, recall@k, MRR against each case's expected chunks.
- **Answers** are scored by code first: correct "I don't know", required facts (regex),
  forbidden text (regex, e.g. injected phrases), and whether a cited chunk was expected.
- **LLM judge** (PASS/FAIL, validated JSON) only for answered cases: is every claim supported
  and does it answer the question. Set `JUDGE_PROVIDER` / `JUDGE_MODEL` to use a different,
  stronger model than the one being graded.
- A test gives every runnable case a hand-written correct answer, so a broken regex in the
  case file fails the build instead of unfairly failing the model.

### Results

No real eval runs yet. This table will only contain numbers produced by `evals.run`.

| Phase | System | LLM | Embeddings | Retrieval hit@4 | Code graders pass | Judge pass | Judge-human agreement |
|---|---|---|---|---|---|---|---|
| 1 | rag | | | | | | |
| 4 | agent | | | | | | |

## Tests

```bash
.venv/bin/pytest             # offline: unit tests + DB tests (needs docker compose up)
.venv/bin/pytest -m ollama   # end to end with local Ollama models
.venv/bin/pytest -m live     # end to end with Anthropic + Voyage (needs keys)
```

## How Phase 1 works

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

- **Chunking:** one chunk per `##` section, prefixed with "Doc title - Section".
- **Ingestion** is idempotent: a chunk is re-embedded only if its text or the embedding
  model changed, and removed sections are deleted.
- **Citations** are `[n]` markers that the model writes and code validates, so a citation
  can only point at a chunk that was actually retrieved. The same mechanism is used for
  both LLM providers, so evals compare them fairly.

## Not verified yet

These were written from documentation, not yet run on a real Ollama install:

- `nomic-embed-text` returns 768-dimensional vectors. If not, `ingest` stops with a clear
  error naming the real size; set `OLLAMA_EMBEDDING_DIM` and run `ingest --rebuild`.
- `llama3.2:1b` is very small. It may not follow the `[n]` citation format or the
  "I don't know" rule reliably; uncited answers are turned into "I don't know" by code.
  If that happens often, try `llama3.2:3b` (about 2 GB).
- `MIN_SIMILARITY=0.25` is an uncalibrated guess.
- Thinking models (such as `qwen3.5`) need `OLLAMA_THINK=false` in `.env` to stay fast.
- Tool calling with `llama3.2:1b`. Ollama lists the model as tool-capable, but a 1B model
  may call the wrong tool, invent arguments (validation rejects them), or loop until the
  step limit. The evals count each of these.
