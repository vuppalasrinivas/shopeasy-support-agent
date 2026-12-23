"""LLM backends behind one small interface: complete(system, user) -> LLMResult.

Pass `schema` (a JSON Schema) to constrain the reply to JSON. Callers still validate it
with Pydantic: a schema shapes output, it does not replace validation.

Every LLM call goes through here, so Phase 5 can add logging (latency, tokens, cost)
in one place.
"""

import re
from dataclasses import dataclass
from typing import Protocol

import anthropic
import httpx

from app.config import Settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"
THINK_TAGS = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class LLMResult:
    text: str
    refused: bool = False  # a safety classifier declined (Anthropic only)


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, schema: dict | None = None) -> LLMResult: ...


class AnthropicLLM:
    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None):
        self.settings = settings
        self.model = settings.anthropic_model
        # api_key=None makes the SDK fall back to its own credential lookup.
        self.client = client or anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def complete(self, system: str, user: str, schema: dict | None = None) -> LLMResult:
        output_config = {"effort": self.settings.anthropic_effort}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs = dict(
            model=self.model,
            max_tokens=self.settings.anthropic_max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config=output_config,
        )
        if self.settings.use_refusal_fallback:
            # If a safety classifier declines, the API retries on a default fallback model.
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        response = self.client.beta.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            return LLMResult("", refused=True)
        # Skip thinking / fallback blocks; keep only the visible answer.
        text = "".join(b.text for b in response.content if b.type == "text")
        return LLMResult(text.strip())


class OllamaLLM:
    """Calls Ollama's native /api/chat endpoint over plain HTTP."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.settings = settings
        self.model = settings.ollama_model
        self.http = http or httpx.Client(base_url=settings.ollama_url, timeout=settings.ollama_timeout_s)

    def complete(self, system: str, user: str, schema: dict | None = None) -> LLMResult:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": self.settings.ollama_num_ctx},
        }
        if self.settings.ollama_think is not None:
            body["think"] = self.settings.ollama_think
        if schema:
            body["format"] = schema  # Ollama structured outputs
        response = self.http.post("/api/chat", json=body)
        response.raise_for_status()
        text = response.json()["message"]["content"]
        # Some models still emit their reasoning inline; never show it to customers.
        return LLMResult(THINK_TAGS.sub("", text).strip())
