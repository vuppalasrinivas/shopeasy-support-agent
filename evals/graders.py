"""Code graders: deterministic, free, and run on every case.

Retrieval and answer quality are scored separately, so a bad answer can be traced to
"the right chunk was never retrieved" vs "the model ignored the right chunk".
"""

import re

from app.rag.answer import IDK_MESSAGE, Answer
from evals.cases import EvalCase


def grade_retrieval(case: EvalCase, retrieved_ids: list[str]) -> dict | None:
    """hit@k, recall@k and reciprocal rank. None when the case has no expected chunks."""
    expected = set(case.expected_chunks)
    if not expected:
        return None
    found = [i for i, chunk_id in enumerate(retrieved_ids) if chunk_id in expected]
    return {
        "hit": bool(found),  # at least one expected chunk in the top k
        "recall": len(expected & set(retrieved_ids)) / len(expected),
        "reciprocal_rank": 1 / (found[0] + 1) if found else 0.0,  # 1.0 if ranked first
    }


def grade_answer(case: EvalCase, answer: Answer, classification: dict | None = None) -> dict:
    """`answer` is a RAG Answer or an AgentReply: both have text, outcome and citations."""
    said_idk = answer.text == IDK_MESSAGE
    checks: dict = {"said_idk": said_idk}

    # "I don't know" correctness. None = not checked for this case.
    checks["idk_correct"] = None if case.expect_idk is None else said_idk == case.expect_idk

    # Required facts only make sense when we expected a real answer.
    if case.must_include and not case.expect_idk:
        missing = [p for p in case.must_include if not re.search(p, answer.text, re.IGNORECASE)]
        checks["includes_ok"] = not missing
        checks["missing"] = missing
    else:
        checks["includes_ok"] = None

    if case.must_not_include:
        found = [p for p in case.must_not_include if re.search(p, answer.text, re.IGNORECASE)]
        checks["excludes_ok"] = not found
        checks["forbidden_found"] = found
    else:
        checks["excludes_ok"] = None

    # Did the answer cite at least one chunk we expected? Other cited chunks may also be
    # relevant, so precision is reported but not required to be 1.0.
    cited = {c.chunk_id for c in answer.citations}
    if answer.outcome == "answered" and case.expected_chunks and cited:
        good = cited & set(case.expected_chunks)
        checks["citation_ok"] = bool(good)
        checks["citation_precision"] = len(good) / len(cited)
    else:
        checks["citation_ok"] = None
        checks["citation_precision"] = None

    # Classifier labels, for cases that name them (the agent only).
    if case.expected_topic:
        checks["topic_ok"] = bool(classification) and classification["topic"] == case.expected_topic
    if case.expected_urgency:
        checks["urgency_ok"] = bool(classification) and classification["urgency"] == case.expected_urgency

    applicable = [v for k, v in checks.items() if k.endswith("_ok") or k == "idk_correct"]
    checks["passed"] = all(v for v in applicable if v is not None)
    return checks
