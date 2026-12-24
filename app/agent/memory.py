"""Conversation memory in Postgres.

Each conversation belongs to one customer. Loading checks the owner, so a conversation id
on its own is not enough to read someone else's chat.
"""

import uuid

import psycopg
from psycopg.types.json import Jsonb


class ConversationNotFound(Exception):
    pass


class UnknownCustomer(Exception):
    pass


def get_or_create(conn: psycopg.Connection, customer_id: str, conversation_id: str | None) -> str:
    if conversation_id:
        row = conn.execute("SELECT customer_id FROM conversations WHERE id = %s", (conversation_id,)).fetchone()
        if row is None or row[0] != customer_id:  # same error either way
            raise ConversationNotFound(f"Conversation {conversation_id} not found.")
        return conversation_id

    if conn.execute("SELECT 1 FROM customers WHERE id = %s", (customer_id,)).fetchone() is None:
        raise UnknownCustomer(f"Unknown customer {customer_id}.")
    new_id = str(uuid.uuid4())
    conn.execute("INSERT INTO conversations (id, customer_id) VALUES (%s, %s)", (new_id, customer_id))
    return new_id


def load(conn: psycopg.Connection, conversation_id: str, max_user_turns: int) -> list[dict]:
    """The last `max_user_turns` user turns and everything after each of them.

    Cutting only at user messages keeps every tool call next to its result.
    """
    messages = [row[0] for row in conn.execute(
        "SELECT content FROM messages WHERE conversation_id = %s ORDER BY id", (conversation_id,))]
    user_positions = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(user_positions) > max_user_turns:
        messages = messages[user_positions[-max_user_turns]:]
    return messages


def save(conn: psycopg.Connection, conversation_id: str, messages: list[dict],
         displays: dict[int, str] | None = None, classification: dict | None = None) -> list[int]:
    """Append messages and return their ids. `displays` maps a message's index to the text
    shown in the UI."""
    displays = displays or {}
    ids = []
    with conn.transaction():
        for i, m in enumerate(messages):
            ids.append(conn.execute(
                "INSERT INTO messages (conversation_id, role, content, display, classification) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (conversation_id, m["role"], Jsonb(m), displays.get(i),
                 Jsonb(classification) if classification and m["role"] == "user" else None),
            ).fetchone()[0])
    return ids


def transcript(conn: psycopg.Connection, conversation_id: str) -> list[dict]:
    """What the customer saw: their messages and the assistant's final replies."""
    return [{"role": role, "text": display} for role, display in conn.execute(
        "SELECT role, display FROM messages WHERE conversation_id = %s AND display IS NOT NULL "
        "ORDER BY id", (conversation_id,))]
