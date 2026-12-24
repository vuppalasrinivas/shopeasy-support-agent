"""LLM backends behind one small interface.

- complete(system, user, schema=None) -> LLMResult: one question, one answer. Pass a JSON
  Schema to constrain the reply to JSON; callers still validate it with Pydantic.
- chat(system, messages, tools, on_text=None) -> ChatTurn: one step of the agent loop, with
  tool calling. If on_text is given, the reply is streamed and on_text gets each text piece.

Messages use a small provider-neutral format (plain dicts, so memory can store them as JSON):
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "input"}],
   "provider": str, "raw": list | None}
  {"role": "tool", "results": [{"call_id", "name", "content": str, "is_error": bool}]}

Both report token usage; app/metrics.py wraps them to log latency, tokens, cost and errors.
"""

import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import anthropic
import httpx

from app.config import Settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"
THINK_TAGS = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0  # Anthropic: includes thinking tokens, which are billed as output


@dataclass
class LLMResult:
    text: str
    refused: bool = False  # a safety classifier declined (Anthropic only)
    usage: Usage = field(default_factory=Usage)


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict | str  # a str means the model sent arguments that were not a JSON object


@dataclass
class ChatTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    refused: bool = False
    # Provider-native assistant content. Anthropic's is sent back unchanged on later steps,
    # because thinking blocks must not be edited out of the conversation.
    raw: list | None = None
    usage: Usage = field(default_factory=Usage)


class LLM(Protocol):
    model: str
    provider: str

    def complete(self, system: str, user: str, schema: dict | None = None) -> LLMResult: ...
    def chat(self, system: str, messages: list[dict], tools: list[dict],
             on_text: Callable[[str], None] | None = None) -> ChatTurn: ...


def assistant_message(turn: ChatTurn, provider: str) -> dict:
    return {"role": "assistant", "content": turn.text,
            "tool_calls": [vars(c) for c in turn.tool_calls], "provider": provider, "raw": turn.raw}


class AnthropicLLM:
    provider = "anthropic"

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None):
        self.settings = settings
        self.model = settings.anthropic_model
        # api_key=None makes the SDK fall back to its own credential lookup.
        self.client = client or anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def _create(self, system: str, messages: list, output_config: dict, tools: list | None = None,
                on_text: Callable[[str], None] | None = None):
        kwargs = dict(model=self.model, max_tokens=self.settings.anthropic_max_tokens,
                      system=system, messages=messages, output_config=output_config)
        if tools:
            kwargs["tools"] = tools
        if self.settings.use_refusal_fallback:
            # If a safety classifier declines, the API retries on a default fallback model.
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        if on_text is None:
            return self.client.beta.messages.create(**kwargs)
        with self.client.beta.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                on_text(text)
            return stream.get_final_message()

    @staticmethod
    def _usage(response) -> Usage:
        u = getattr(response, "usage", None)
        return Usage(u.input_tokens, u.output_tokens) if u else Usage()

    def complete(self, system: str, user: str, schema: dict | None = None) -> LLMResult:
        output_config = {"effort": self.settings.anthropic_effort}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        response = self._create(system, [{"role": "user", "content": user}], output_config)
        if response.stop_reason == "refusal":
            return LLMResult("", refused=True, usage=self._usage(response))
        # Skip thinking / fallback blocks; keep only the visible answer.
        return LLMResult("".join(b.text for b in response.content if b.type == "text").strip(),
                         usage=self._usage(response))

    def chat(self, system: str, messages: list[dict], tools: list[dict],
             on_text: Callable[[str], None] | None = None) -> ChatTurn:
        response = self._create(system, [self._to_wire(m) for m in messages],
                                {"effort": self.settings.anthropic_effort}, tools, on_text)
        if response.stop_reason == "refusal":
            return ChatTurn("", refused=True, usage=self._usage(response))
        return ChatTurn(
            text="".join(b.text for b in response.content if b.type == "text").strip(),
            tool_calls=[ToolCall(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"],
            raw=[b.model_dump(mode="json", exclude_none=True) for b in response.content],
            usage=self._usage(response),
        )

    @staticmethod
    def _to_wire(m: dict) -> dict:
        if m["role"] == "user":
            return {"role": "user", "content": m["content"]}
        if m["role"] == "tool":
            # All results of one step go back in a single user message.
            return {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": r["call_id"], "content": r["content"],
                 "is_error": r["is_error"]} for r in m["results"]]}
        if m.get("provider") == "anthropic" and m.get("raw"):
            return {"role": "assistant", "content": m["raw"]}  # replay unchanged
        blocks = [{"type": "text", "text": m["content"]}] if m["content"] else []
        blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"]}
                   for c in m["tool_calls"]]
        return {"role": "assistant", "content": blocks or [{"type": "text", "text": "(no reply)"}]}


class OllamaLLM:
    """Calls Ollama's native /api/chat endpoint over plain HTTP."""

    provider = "ollama"

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.settings = settings
        self.model = settings.ollama_model
        self.http = http or httpx.Client(base_url=settings.ollama_url, timeout=settings.ollama_timeout_s)

    def _post(self, body: dict, on_text: Callable[[str], None] | None = None) -> tuple[dict, Usage]:
        body = {"model": self.model, "stream": on_text is not None,
                "options": {"temperature": 0, "num_ctx": self.settings.ollama_num_ctx}, **body}
        if self.settings.ollama_think is not None:
            body["think"] = self.settings.ollama_think
        if on_text is None:
            response = self.http.post("/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
            return data["message"], Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0))

        # Streaming: one JSON object per line; the last one has done=true and the token counts.
        message: dict = {"content": "", "tool_calls": []}
        data: dict = {}
        with self.http.stream("POST", "/api/chat", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                part = data.get("message") or {}
                if part.get("content"):
                    message["content"] += part["content"]
                    on_text(part["content"])
                message["tool_calls"] += part.get("tool_calls") or []
        return message, Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0))

    @staticmethod
    def _clean(text: str | None) -> str:
        # Some models still emit their reasoning inline; never show it to customers.
        return THINK_TAGS.sub("", text or "").strip()

    def complete(self, system: str, user: str, schema: dict | None = None) -> LLMResult:
        body = {"messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        if schema:
            body["format"] = schema  # Ollama structured outputs
        message, usage = self._post(body)
        return LLMResult(self._clean(message["content"]), usage=usage)

    def chat(self, system: str, messages: list[dict], tools: list[dict],
             on_text: Callable[[str], None] | None = None) -> ChatTurn:
        wire = [{"role": "system", "content": system}]
        for m in messages:
            wire.extend(self._to_wire(m))
        message, usage = self._post({
            "messages": wire,
            "tools": [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                for t in tools],
        }, on_text)
        calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):  # some models send arguments as a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass  # left as a string; run_tool reports it as invalid input
            calls.append(ToolCall(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}", fn.get("name", ""), args))
        return ChatTurn(self._clean(message.get("content")), calls, usage=usage)

    @staticmethod
    def _to_wire(m: dict) -> list[dict]:
        if m["role"] == "user":
            return [{"role": "user", "content": m["content"]}]
        if m["role"] == "tool":
            return [{"role": "tool", "tool_name": r["name"], "content": r["content"]} for r in m["results"]]
        out = {"role": "assistant", "content": m["content"]}
        if m["tool_calls"]:
            out["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["input"]}}
                                 for c in m["tool_calls"]]
        return [out]
