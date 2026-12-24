import pytest

from app.agent.router import choose_route

EASY = {"topic": "returns", "urgency": "low", "valid": True}


@pytest.fixture
def s(settings):
    return settings.model_copy(update={"routing_enabled": True, "route_min_similarity": 0.6})


def route(s, message="How long do I have to return shoes?", label=EASY, top=0.8, history=()):
    return choose_route(message, list(history), label, top, s)


def test_policy_question_with_a_strong_match_goes_to_the_small_model(s):
    assert route(s).tier == "small"


@pytest.mark.parametrize("kwargs,reason", [
    ({"message": "Where is ord-10004?"}, "about a specific order"),
    ({"history": [{"role": "user", "content": "<customer_message>ORD-10001</customer_message>"}],
      "message": "refund it"}, "about a specific order"),
    ({"label": {**EASY, "valid": False}}, "classifier failed"),
    ({"label": {**EASY, "topic": "order"}}, "order topic"),
    ({"label": {**EASY, "urgency": "high"}}, "high urgency"),
    ({"top": 0.59}, "weak policy match"),
])
def test_anything_harder_goes_to_the_large_model(s, kwargs, reason):
    r = route(s, **kwargs)
    assert r.tier == "large" and r.reason.startswith(reason)


def test_routing_off_always_uses_the_large_model(s):
    assert route(s.model_copy(update={"routing_enabled": False})).tier == "large"
