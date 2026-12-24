# ShopEasy Support Agent

An AI customer support agent for a fictional online store, built step by step without
agent frameworks (no LangChain, no LangGraph). Portfolio project.

It answers policy questions from the store's documents with citations, looks up the
customer's own orders, opens tickets, and submits refund requests that only a human can
approve. Every message is classified, routed to a small or large model, and logged with
its latency, tokens, cost and errors.

**Status:** all 5 phases built. The offline test suite passes. The evals have **not** been
run against real models yet, so the results table below is still empty, on purpose.

## Architecture

```mermaid
flowchart LR
    customer([Customer]) --> chat[Streamlit chat :8501]
    staff([Support staff]) --> admin[Streamlit admin]
    chat -->|X-Customer-Id| api[FastAPI :8000]
    admin -->|X-Admin-Token| api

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
    agent --> retrieve[Retrieve policy chunks]

    route -->|easy| small[Small LLM]
    route -->|everything else| large[Large LLM]
    small & large & embed[Embeddings] --- models[(Ollama, or Anthropic + Voyage APIs)]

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
| API / UI | FastAPI / Streamlit | |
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
cp .env.example .env          # optional: change ADMIN_TOKEN, models, or add API keys
docker compose up --build
```

The first start pulls about 3.6 GB of models into a Docker volume and embeds the policy
documents. Later starts take seconds.

- Chat and admin pages: http://localhost:8501 (admin token: `ADMIN_TOKEN` from `.env`,
  default `change-me`)
- API docs: http://localhost:8000/docs

Services: `db` (Postgres + pgvector), `ollama`, `ollama-pull` (one-time model download),
`api` (runs `app.cli setup`, then uvicorn), `ui` (Streamlit). The API and UI only listen
on 127.0.0.1.

On a Mac, Ollama inside Docker can't use the GPU, so replies are slower than with the
Ollama desktop app. For faster local development, use the setup below.

## Local development

Requires Python 3.10+, Docker, and Ollama.

```bash
# 1. Ollama + models (about 3.6 GB)
ollama pull llama3.2:3b
ollama pull llama3.2:1b
ollama pull nomic-embed-text

# 2. Python environment
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,ui]"
cp .env.example .env

# 3. Postgres + pgvector on localhost:5433, then tables, documents and demo data
docker compose up -d --wait db
.venv/bin/python -m app.cli setup

# 4. Run
.venv/bin/uvicorn app.api:app --reload             # API on :8000
.venv/bin/streamlit run ui/streamlit_app.py        # UI on :8501
```

Command line, without the UI:

```bash
.venv/bin/python -m app.cli ask "Can I return headphones after 20 days?"   # Phase 1 RAG only
.venv/bin/python -m app.cli chat --customer CUST-001                      # the agent
.venv/bin/python -m app.cli refunds                                       # pending refunds
.venv/bin/python -m app.cli refunds approve 1 --reviewer sam
.venv/bin/python -m app.cli seed                                          # reset demo data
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
- **Admin page:** approve or reject pending refunds (with your name), and see message
  count, error rate, p50/p95 latency, tokens and cost by route.
- **Admin API:** `/admin/refunds`, `/admin/refunds/{id}/decision`, `/admin/metrics`, all
  behind `X-Admin-Token`. With no `ADMIN_TOKEN` set, they are off.

## Running the evals

```bash
.venv/bin/python -m evals.run --no-judge                   # agent, all 50 cases, routing as configured
.venv/bin/python -m evals.run --system rag --no-judge      # Phase 1 pipeline (43 cases, 7 pending)
.venv/bin/python -m evals.run --routing off --no-judge     # every reply from the large model
.venv/bin/python -m evals.compare evals/results/<routing-off>.jsonl evals/results/<routing-on>.jsonl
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

## Tests

```bash
.venv/bin/pytest             # offline: unit tests + DB tests (needs `docker compose up -d db`)
.venv/bin/pytest -m ollama   # end to end with local Ollama models
.venv/bin/pytest -m live     # end to end with Anthropic + Voyage (needs keys)
```

The offline suite uses scripted LLMs and a fake embedder, so it checks the plumbing,
safety rules and graders, not model quality. Model quality is what the evals are for.

## Known failures and limits

Not verified yet:

- **No real eval results.** Everything was built and tested offline; the models were not
  available on the build machine.
- **Small local models.** `llama3.2:1b` and `3b` may ignore the `[n]` citation format (code
  turns uncited answers into "I don't know"), call the wrong tool, or loop until the step
  limit. The evals count each of these.
- **Uncalibrated thresholds:** `MIN_SIMILARITY=0.25` and `ROUTE_MIN_SIMILARITY=0.6` are
  guesses until real similarity scores are checked with `app.cli ask`.
- **Docker image and Streamlit pages** were not built or opened on the build machine. The
  Compose file passes `docker compose config`, and the UI's API client has tests.

Known limits of the design:

- `X-Customer-Id` stands in for real authentication, and the admin token is one shared
  secret. A real deployment needs login sessions and per-user admin accounts.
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
- Lessons from the real-model eval runs will be added once they exist.
