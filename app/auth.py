"""Logins and sessions (Phase 6).

Passwords are hashed with scrypt from the standard library. A session is a random token
given to the browser (in an httpOnly cookie, set by the Next.js server); only its SHA-256
is stored, so a database leak doesn't hand out live sessions.

Every API permission check starts from `user_for_token`: the customer id and the role
come from here, never from the request body or a header the caller chooses.
"""

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import psycopg

from app.config import Settings

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1


@dataclass(frozen=True)
class User:
    id: int
    email: str
    name: str
    role: str  # "customer" | "admin"
    customer_id: str | None


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P)
    return "scrypt${}${}".format(base64.b64encode(salt).decode(), base64.b64encode(digest).decode())


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split("$")
        expected = base64.b64decode(digest)
        actual = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt),
                                n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P)
    except ValueError:
        return False
    return hmac.compare_digest(actual, expected)


# Checked when the email is unknown too, so a wrong email takes as long as a wrong password.
_DUMMY_HASH = hash_password(secrets.token_hex(8))
_USER_COLUMNS = "u.id, u.email, u.name, u.role, u.customer_id"


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def login(conn: psycopg.Connection, email: str, password: str, ttl_hours: int) -> tuple[str, User] | None:
    row = conn.execute(f"SELECT {_USER_COLUMNS}, u.password_hash FROM users u WHERE lower(u.email) = lower(%s)",
                       (email.strip(),)).fetchone()
    if not verify_password(password, row[5] if row else _DUMMY_HASH) or row is None:
        return None
    token = secrets.token_urlsafe(32)
    conn.execute("INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
                 (_token_hash(token), row[0], datetime.now(timezone.utc) + timedelta(hours=ttl_hours)))
    return token, User(*row[:5])


def user_for_token(conn: psycopg.Connection, token: str) -> User | None:
    row = conn.execute(
        f"SELECT {_USER_COLUMNS} FROM sessions s JOIN users u ON u.id = s.user_id "
        "WHERE s.token_hash = %s AND s.expires_at > now()", (_token_hash(token),)).fetchone()
    return User(*row) if row else None


def logout(conn: psycopg.Connection, token: str) -> None:
    conn.execute("DELETE FROM sessions WHERE token_hash = %s", (_token_hash(token),))


def demo_users(s: Settings) -> list[tuple[str, str, str, str | None, str]]:
    """(email, name, role, customer_id, password). Passwords come from settings / .env."""
    return [
        ("admin@shopeasy.test", "Sam (Support Lead)", "admin", None, s.demo_admin_password),
        ("alice@example.com", "Alice Chen", "customer", "CUST-001", s.demo_customer_password),
        ("bob@example.com", "Bob Kumar", "customer", "CUST-002", s.demo_customer_password),
    ]


def seed_users(conn: psycopg.Connection, s: Settings) -> int:
    """Create the demo logins. Needs the customers to exist (app/store/seed.py)."""
    users = demo_users(s)
    with conn.transaction():
        conn.execute("TRUNCATE sessions, users RESTART IDENTITY")
        for email, name, role, customer_id, password in users:
            conn.execute("INSERT INTO users (email, name, role, customer_id, password_hash) "
                         "VALUES (%s, %s, %s, %s, %s)", (email, name, role, customer_id, hash_password(password)))
    return len(users)
