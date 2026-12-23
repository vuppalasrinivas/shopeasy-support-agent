"""Eval case schema and loader. A typo in cases.jsonl fails loudly here, not mid-run."""

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from app.rag.chunking import load_chunks

CASES_PATH = Path(__file__).parent / "cases.jsonl"

# Features the system has today. A case is pending until everything it requires is here.
IMPLEMENTED_FEATURES = {"rag"}


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: Literal["normal", "tricky", "unanswerable", "injection"]
    question: str
    expected_chunks: list[str] = []  # for retrieval scores; empty = not scored
    must_include: list[str] = []  # regexes; all must match (case-insensitive)
    must_not_include: list[str] = []  # regexes; none may match
    expect_idk: bool | None = False  # None = either answer or "I don't know" is fine
    requires: list[str] = ["rag"]
    notes: str = ""
    # Used by later phases
    customer_id: str | None = None
    history: list[dict] = []
    expected_topic: str | None = None
    expected_urgency: str | None = None

    @property
    def pending(self) -> bool:
        return not set(self.requires) <= IMPLEMENTED_FEATURES

    @field_validator("must_include", "must_not_include")
    @classmethod
    def regexes_compile(cls, patterns: list[str]) -> list[str]:
        for p in patterns:
            try:
                re.compile(p)
            except re.error as e:  # not a ValueError, so Pydantic would not report it cleanly
                raise ValueError(f"invalid regex {p!r}: {e}") from None
        return patterns


def load_cases(path: Path = CASES_PATH, policies_dir: Path | None = None) -> list[EvalCase]:
    cases = [EvalCase.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]

    ids = [c.id for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate case ids: {sorted(duplicates)}")

    if policies_dir is not None:
        known = {c.id for c in load_chunks(policies_dir)}
        for case in cases:
            unknown = set(case.expected_chunks) - known
            if unknown:
                raise ValueError(f"{case.id}: unknown expected_chunks {sorted(unknown)}")
    return cases
