"""LLM backends with mocked transports: no network."""

import json
from types import SimpleNamespace

import httpx
import pytest

from app.llm import FALLBACK_BETA, AnthropicLLM, OllamaLLM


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
