"""LLM backends with mocked transports: no network."""

import json
from types import SimpleNamespace

import httpx
import pytest

from app.llm import FALLBACK_BETA, AnthropicLLM, ChatTurn, OllamaLLM, ToolCall, assistant_message


def ollama_client(handler):
    return httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))


def test_ollama_request_and_response(settings):
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": " 15 days [1]. "}})

    result = OllamaLLM(settings, ollama_client(handler)).complete("SYS", "USER")

    assert result.text == "15 days [1]."
    assert not result.refused
    assert seen["path"] == "/api/chat"
    body = seen["body"]
    assert body["model"] == settings.ollama_model
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    assert body["stream"] is False
    assert "think" not in body  # unset by default: models without thinking may reject it
    assert body["options"] == {"temperature": 0, "num_ctx": settings.ollama_num_ctx}


def test_ollama_think_sent_only_when_configured(settings):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "x"}})

    s = settings.model_copy(update={"ollama_think": False})
    OllamaLLM(s, ollama_client(handler)).complete("s", "u")
    assert bodies[0]["think"] is False


def test_ollama_schema_is_sent_as_format(settings):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"a": 1}'}})

    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    assert OllamaLLM(settings, ollama_client(handler)).complete("s", "u", schema).text == '{"a": 1}'
    assert bodies[0]["format"] == schema


def test_ollama_strips_inline_reasoning(settings):
    content = "<think>\nlet me reason\n</think>\n\n15 days [1]."
    handler = lambda r: httpx.Response(200, json={"message": {"content": content}})
    assert OllamaLLM(settings, ollama_client(handler)).complete("s", "u").text == "15 days [1]."


def test_ollama_http_error_is_raised(settings):
    handler = lambda r: httpx.Response(404, json={"error": "model 'qwen3.5:4b' not found"})
    with pytest.raises(httpx.HTTPStatusError):
        OllamaLLM(settings, ollama_client(handler)).complete("s", "u")


class FakeAnthropic:
    def __init__(self, response):
        self.response = response
        self.kwargs = None
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def anthropic_response(blocks, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, content=blocks)


def test_anthropic_joins_text_blocks_and_sends_config(settings):
    client = FakeAnthropic(anthropic_response([
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text="15 days "),
        SimpleNamespace(type="text", text="[1]."),
    ]))

    result = AnthropicLLM(settings, client).complete("SYS", "USER")

    assert result.text == "15 days [1]."
    kw = client.kwargs
    assert kw["model"] == settings.anthropic_model
    assert kw["system"] == "SYS"
    assert kw["messages"] == [{"role": "user", "content": "USER"}]
    assert kw["output_config"] == {"effort": settings.anthropic_effort}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"


def test_anthropic_schema_goes_in_output_config(settings):
    client = FakeAnthropic(anthropic_response([SimpleNamespace(type="text", text='{"a": 1}')]))
    schema = {"type": "object"}
    AnthropicLLM(settings, client).complete("s", "u", schema)
    assert client.kwargs["output_config"] == {
        "effort": settings.anthropic_effort,
        "format": {"type": "json_schema", "schema": schema},
    }


def test_anthropic_fallback_can_be_disabled(settings):
    client = FakeAnthropic(anthropic_response([SimpleNamespace(type="text", text="x")]))
    s = settings.model_copy(update={"use_refusal_fallback": False})
    AnthropicLLM(s, client).complete("s", "u")
    assert "fallbacks" not in client.kwargs and "betas" not in client.kwargs


def test_anthropic_refusal(settings):
    client = FakeAnthropic(anthropic_response([], stop_reason="refusal"))
    assert AnthropicLLM(settings, client).complete("s", "u").refused


# ---- chat(): tool calling and message formats ----

TOOLS = [{"name": "get_order", "description": "Look up an order.",
          "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}}}]


class Block(SimpleNamespace):
    def model_dump(self, mode=None, exclude_none=False):
        return {k: v for k, v in vars(self).items() if not (exclude_none and v is None)}


def conversation(provider_turn: ChatTurn, provider: str):
    return [
        {"role": "user", "content": "Where is ORD-10001?"},
        assistant_message(provider_turn, provider),
        {"role": "tool", "results": [{"call_id": "tu_1", "name": "get_order",
                                      "content": '{"status": "delivered"}', "is_error": False}]},
    ]


def test_anthropic_chat_parses_tool_use_and_keeps_raw_blocks(settings):
    client = FakeAnthropic(anthropic_response([
        Block(type="thinking", thinking="", signature="sig"),
        Block(type="tool_use", id="tu_1", name="get_order", input={"order_id": "ORD-10001"}),
    ], stop_reason="tool_use"))

    turn = AnthropicLLM(settings, client).chat("SYS", [{"role": "user", "content": "hi"}], TOOLS)

    assert turn.tool_calls == [ToolCall("tu_1", "get_order", {"order_id": "ORD-10001"})]
    assert turn.raw[0] == {"type": "thinking", "thinking": "", "signature": "sig"}
    assert client.kwargs["tools"] == TOOLS


def test_anthropic_replays_raw_assistant_content_and_groups_tool_results(settings):
    raw = [{"type": "thinking", "thinking": "", "signature": "sig"},
           {"type": "tool_use", "id": "tu_1", "name": "get_order", "input": {"order_id": "ORD-10001"}}]
    turn = ChatTurn("", [ToolCall("tu_1", "get_order", {"order_id": "ORD-10001"})], raw=raw)
    client = FakeAnthropic(anthropic_response([Block(type="text", text="Delivered.")]))

    AnthropicLLM(settings, client).chat("SYS", conversation(turn, "anthropic"), TOOLS)

    sent = client.kwargs["messages"]
    assert sent[1] == {"role": "assistant", "content": raw}  # unchanged, thinking block included
    assert sent[2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu_1", "content": '{"status": "delivered"}', "is_error": False}]}


def test_anthropic_rebuilds_assistant_turns_from_other_providers(settings):
    turn = ChatTurn("Checking.", [ToolCall("tu_1", "get_order", {"order_id": "ORD-10001"})])
    client = FakeAnthropic(anthropic_response([Block(type="text", text="ok")]))
    AnthropicLLM(settings, client).chat("SYS", conversation(turn, "ollama"), TOOLS)
    assert client.kwargs["messages"][1]["content"] == [
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "tu_1", "name": "get_order", "input": {"order_id": "ORD-10001"}}]


def test_anthropic_chat_refusal(settings):
    client = FakeAnthropic(anthropic_response([], stop_reason="refusal"))
    assert AnthropicLLM(settings, client).chat("SYS", [], TOOLS).refused


def test_ollama_chat_request_and_tool_calls(settings):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "get_order", "arguments": {"order_id": "ORD-10001"}}},
            {"function": {"name": "get_order", "arguments": '{"order_id": "ORD-10003"}'}},
            {"function": {"name": "get_order", "arguments": "{broken"}},
        ]}})

    turn0 = ChatTurn("", [ToolCall("tu_1", "get_order", {"order_id": "ORD-10001"})])
    turn = OllamaLLM(settings, ollama_client(handler)).chat("SYS", conversation(turn0, "ollama"), TOOLS)

    assert [c.input for c in turn.tool_calls] == [
        {"order_id": "ORD-10001"}, {"order_id": "ORD-10003"}, "{broken"]  # string args parsed when valid
    assert len({c.id for c in turn.tool_calls}) == 3  # ids generated when Ollama sends none
    body = bodies[0]
    assert body["tools"] == [{"type": "function", "function": {
        "name": "get_order", "description": "Look up an order.", "parameters": TOOLS[0]["input_schema"]}}]
    assert body["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Where is ORD-10001?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "get_order", "arguments": {"order_id": "ORD-10001"}}}]},
        {"role": "tool", "tool_name": "get_order", "content": '{"status": "delivered"}'},
    ]


# ---- token usage (Phase 5) ----

def test_ollama_reports_token_counts(settings):
    def handler(request):
        return httpx.Response(200, json={"message": {"content": "x"}, "prompt_eval_count": 812, "eval_count": 37})

    llm = OllamaLLM(settings, ollama_client(handler))
    assert vars(llm.complete("s", "u").usage) == {"input_tokens": 812, "output_tokens": 37}
    assert vars(llm.chat("s", [{"role": "user", "content": "hi"}], []).usage) == {"input_tokens": 812,
                                                                                    "output_tokens": 37}


def test_anthropic_reports_token_counts(settings):
    response = anthropic_response([SimpleNamespace(type="text", text="hi")])
    response.usage = SimpleNamespace(input_tokens=1200, output_tokens=340)
    llm = AnthropicLLM(settings, FakeAnthropic(response))
    assert vars(llm.complete("s", "u").usage) == {"input_tokens": 1200, "output_tokens": 340}
