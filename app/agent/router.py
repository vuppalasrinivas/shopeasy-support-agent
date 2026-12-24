"""Send easy questions to the small model, everything else to the large one.

Rules in code, not another LLM call: they are free, instant, and easy to explain. The
evals (`evals.run --routing on|off`, then `evals.compare`) check that quality holds.
"""

import re
from dataclasses import dataclass
from typing import Literal

from app.config import Settings

ORDER_ID = re.compile(r"\bORD-\d{5}\b", re.IGNORECASE)


@dataclass
class Route:
    tier: Literal["small", "large"]
    reason: str


def choose_route(message: str, history: list[dict], label: dict, top_similarity: float,
                 settings: Settings) -> Route:
    """`label` is the classifier output plus "valid"; `history` is the loaded memory."""
    if not settings.routing_enabled:
        return Route("large", "routing off")
    earlier_user_text = " ".join(m["content"] for m in history if m["role"] == "user")
    if ORDER_ID.search(message) or ORDER_ID.search(earlier_user_text):
        return Route("large", "about a specific order: needs tools")
    if not label["valid"]:
        return Route("large", "classifier failed")
    if label["topic"] == "order":
        return Route("large", "order topic: likely needs tools")
    if label["urgency"] == "high":
        return Route("large", "high urgency")
    if top_similarity < settings.route_min_similarity:
        return Route("large", "weak policy match")
    return Route("small", "policy question with a strong match")
