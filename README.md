# ShopEasy Support Agent

An AI customer support agent for a fictional online store, built step by step without
agent frameworks. Portfolio project.

**Status:** Phase 1 (RAG chatbot). Code and offline tests done; not yet run against real
models.

## Stack

| Part | Default (free, local) | Alternative (API keys) |
|---|---|---|
| LLM | Ollama `qwen3.5:4b` | Anthropic `claude-opus-5-5` |
| Embeddings | Ollama `qwen3-embedding:0.6b` (1024 dims) | Voyage AI `voyage-4` (1024 dims) |
| Vector store | PostgreSQL 17 + pgvector (Docker) | |
| API | FastAPI | |
| Tests | pytest | |

Switch backends with `LLM_PROVIDER` and `EMBEDDING_PROVIDER` in `.env`. All model names
live in `app/config.py` and can be overridden from `.env`.

## Setup

Requires Python 3.10+, Docker, and Ollama.

```bash
# 1. Ollama + models (about 4.5 GB)
brew install ollama            # or download the app from ollama.com
ollama serve                   # leave running (the desktop app does this for you)
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b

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

## Tests

```bash
.venv/bin/pytest             # offline: unit tests + DB tests (needs docker compose up)
.venv/bin/pytest -m ollama   # end to end with local Ollama models
.venv/bin/pytest -m live     # end to end with Anthropic + Voyage (needs keys)
```

## How Phase 1 works

```
question ──► embed (queries get an instruction prefix; documents don't)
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

- `"think": false` disables thinking for `qwen3.5:4b`. If replies are slow or contain
  reasoning, switch `OLLAMA_MODEL` to `gemma3:4b` (no thinking mode).
- `qwen3-embedding:0.6b` returns 1024-dimensional vectors. If not, `ingest` stops with a
  clear error naming the real size; set `EMBEDDING_DIM` and run `ingest --rebuild`.
- `MIN_SIMILARITY=0.25` is an uncalibrated guess.
