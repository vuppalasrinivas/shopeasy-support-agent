"""Tool inputs, the session context, and the error type tools raise.

The customer ID is deliberately NOT a tool input. It comes from the logged-in session
(SessionContext), and every input model forbids extra fields, so neither the model nor a
prompt injection can make a tool act for another customer.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


@dataclass(frozen=True)
class SessionContext:
    customer_id: str  # set by the server from the authenticated session, never by the LLM
    # Set by the agent for the message being handled, so tickets and refund requests link
    # back to their conversation and carry the classifier's urgency.
    conversation_id: str | None = None
    urgency: str | None = None


class ToolError(Exception):
    """An expected failure. The message is safe to show the model and the customer."""


OrderId = Annotated[str, StringConstraints(pattern=r"^ORD-\d{5}$")]


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    @field_validator("order_id", mode="before", check_fields=False)
    @classmethod
    def normalise_order_id(cls, v):
        return v.strip().upper() if isinstance(v, str) else v  # accept "ord-10001"


class GetOrderInput(ToolInput):
    order_id: OrderId = Field(description="Order number, e.g. ORD-10001")


class CreateTicketInput(ToolInput):
    category: Literal["order", "shipping", "returns", "billing", "product", "account", "other"]
    subject: str = Field(min_length=5, max_length=120, description="Short summary of the issue")
    description: str = Field(min_length=10, max_length=2000, description="What happened, in detail")
    order_id: OrderId | None = Field(default=None, description="Related order number, if any")


class RequestRefundInput(ToolInput):
    order_id: OrderId = Field(description="Order number, e.g. ORD-10001")
    reason: str = Field(min_length=10, max_length=500, description="Why the customer wants a refund")
    amount_cents: int | None = Field(
        default=None, gt=0, description="Partial refund in cents. Omit to refund the item total."
    )


class SearchPoliciesInput(ToolInput):
    query: str = Field(min_length=3, max_length=500,
                       description="What to look up, e.g. 'return window for electronics'")
