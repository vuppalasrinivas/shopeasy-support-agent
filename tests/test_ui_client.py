"""The Streamlit pages' API client, with a mocked transport (Streamlit is not needed)."""

import json

import httpx
import pytest

from ui.api_client import ApiClient, ApiError


def client(handler, token="secret"):
    return ApiClient("http://api.test", token,
                     httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handler)))


def test_chat_sends_customer_header_and_body():
    seen = {}

    def handler(request):
        seen.update(path=request.url.path, customer=request.headers["X-Customer-Id"], body=json.loads(request.content))
        return httpx.Response(200, json={"reply": "hi"})

    assert client(handler).chat("CUST-001", "hello", "conv-1") == {"reply": "hi"}
    assert seen == {"path": "/chat", "customer": "CUST-001",
                    "body": {"message": "hello", "conversation_id": "conv-1"}}


def test_admin_calls_send_the_token():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.url.params.get("status"),
                     request.headers["X-Admin-Token"]))
        return httpx.Response(200, json=[] if request.method == "GET" else {"status": "approved"})

    c = client(handler)
    c.refunds("")
    c.decide(3, True, "sam")
    assert seen == [("GET", "/admin/refunds", "", "secret"), ("POST", "/admin/refunds/3/decision", None, "secret")]


def test_errors_carry_the_api_detail():
    c = client(lambda request: httpx.Response(409, json={"detail": "already decided"}))
    with pytest.raises(ApiError) as e:
        c.decide(1, False, "sam")
    assert e.value.status == 409 and e.value.detail == "already decided"


def test_unreachable_api_is_a_clear_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError, match="Can't reach the API"):
        client(handler).metrics()
