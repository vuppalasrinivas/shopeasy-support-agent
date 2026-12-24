"""A predictable stand-in for the LLM, for the end-to-end test and the local demo server.

It follows simple rules instead of a model, so the refund flow runs the same way every
time and without Ollama:
  - "refund" and an order number -> request_refund
  - an order number              -> get_order
  - "ticket" or "human"          -> create_ticket
  - otherwise                    -> a one-sentence answer from the first source, cited [1]
After a tool result it writes a short reply from that result. Text is streamed word by
word when the agent asks for streaming. It is test code: never used by the app itself.
"""

import json
import re

from app.llm import ChatTurn, LLMResult, ToolCall, Usage
from app.rag.chunking import Chunk
from app.rag.retrieve import RetrievedChunk

ORDER_ID = re.compile(r"\bORD-\d{5}\b", re.IGNORECASE)
CUSTOMER_MESSAGE = re.compile(r"<customer_message>\n(.*)\n</customer_message>", re.DOTALL)
SOURCE = re.compile(r'<source id="1" title="[^"]*">\n(.*?)\n</source>', re.DOTALL)


class RuleBasedLLM:
    provider = "scripted"

    def __init__(self, model: str = "scripted-demo"):
        self.model = model

    def complete(self, system, user, schema=None) -> LLMResult:  # the classifier
        text = user.lower()
        topic = "returns" if "refund" in text or "return" in text else "order" if ORDER_ID.search(text) else "other"
        urgency = "medium" if ORDER_ID.search(text) else "low"
        return LLMResult(json.dumps({"topic": topic, "urgency": urgency}), usage=Usage(120, 12))

    def chat(self, system, messages, tools, on_text=None) -> ChatTurn:
        last = messages[-1]
        if last["role"] == "tool":
            turn = ChatTurn(self._after_tool(last["results"][0]))
        else:
            turn = self._first_step(last["content"], len(messages))
        if on_text and turn.text:
            for word in turn.text.split(" "):
                on_text(word + " ")
        turn.usage = Usage(900, len(turn.text.split()) + 5)
        return turn

    def _first_step(self, content: str, n: int) -> ChatTurn:
        match = CUSTOMER_MESSAGE.search(content)
        message = match.group(1) if match else content
        order = ORDER_ID.search(message)
        lower = message.lower()
        if order and "refund" in lower:
            reason = message if len(message) >= 10 else f"Customer asked: {message}"
            return ChatTurn("", [ToolCall(f"call_{n}", "request_refund",
                                          {"order_id": order.group(0).upper(), "reason": reason[:500]})])
        if order:
            return ChatTurn("", [ToolCall(f"call_{n}", "get_order", {"order_id": order.group(0).upper()})])
        if "ticket" in lower or "human" in lower:
            return ChatTurn("", [ToolCall(f"call_{n}", "create_ticket", {
                "category": "other", "subject": "Customer asked for a person",
                "description": message if len(message) >= 10 else f"Customer asked: {message}"})])
        source = SOURCE.search(content)
        if not source:
            return ChatTurn("I don't know.")
        body = source.group(1).split("\n\n", 1)[-1]  # skip the "Title - Section" line
        sentence = re.split(r"(?<=[.!?])\s", body.strip(), maxsplit=1)[0]
        return ChatTurn(f"{sentence} [1]")

    @staticmethod
    def _after_tool(result: dict) -> str:
        if result["is_error"]:
            return f"I couldn't do that. {result['content'].removeprefix('Error: ')}"
        data = json.loads(result["content"])
        if "refund_request_id" in data:
            return (f"I've submitted refund request {data['refund_request_id']} for ${data['amount']}. "
                    "A ShopEasy team member will review it, and you'll see the decision here.")
        if "ticket_id" in data:
            return f"I've opened ticket {data['ticket_id']}. A team member will follow up by email."
        when = data.get("delivered_on") or data.get("shipped_on") or data.get("placed_on")
        return f"Your order {data['order_id']} is {data['status']} (last update {when})."


STOPWORDS = {"have", "long", "what", "when", "does", "with", "your", "this", "that", "from", "about", "would",
              "like", "please", "there", "they", "will", "item", "items", "order"}


def keyword_retriever(chunks: list[Chunk]):
    """Word-overlap search over the policy chunks, for the demo server, which has no
    embedding model. Returns a function with the same shape as app.rag.retrieve.retrieve,
    except that it receives the question text instead of a vector."""
    def terms(text: str) -> set[str]:
        return {re.sub(r"(ing|s)$", "", w) for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3} - STOPWORDS

    def retrieve(conn, query_text: str, top_k: int) -> list[RetrievedChunk]:
        words = terms(query_text)
        scored = []
        for c in chunks:
            # A word in the section title counts three times as much as one in the text.
            score = len(words & terms(c.content)) + 2 * len(words & terms(c.section))
            if score:
                scored.append(RetrievedChunk(c.id, c.doc_title, c.section, c.content, min(0.95, 0.3 + 0.1 * score)))
        return sorted(scored, key=lambda c: c.similarity, reverse=True)[:top_k]
    return retrieve
