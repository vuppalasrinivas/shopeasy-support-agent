"""Hybrid search and reranking (Phase 8): full-text search, rank fusion, the reranker step,
and the "I don't know" gate staying on vector similarity. Real Postgres, fake embedder."""

import pytest

from app.config import PROJECT_ROOT
from app.llm import LLMResult
from app.rag.answer import IDK_MESSAGE, RagService
from app.rag.ingest import ingest
from app.rag.retrieve import RetrievedChunk, keyword_search, make_retriever, retrieve, rrf
from tests.conftest import FakeEmbedder, FakeLLM

POLICIES = PROJECT_ROOT / "data" / "policies"


def chunk(cid, sim=0.5):
    return RetrievedChunk(cid, "T", "S", f"text of {cid}", sim)


@pytest.fixture
def indexed(db_conn):
    embedder = FakeEmbedder()
    ingest(db_conn, embedder, POLICIES)
    return db_conn, embedder


def test_rrf_rewards_chunks_both_rankings_agree_on():
    fused = rrf([[chunk("a"), chunk("b"), chunk("c")], [chunk("b"), chunk("d"), chunk("a")]])
    # b: 1/62 + 1/61 > a: 1/61 + 1/63 > d: 1/62 > c: 1/63
    assert [c.id for c in fused] == ["b", "a", "d", "c"]


def test_keyword_search_matches_any_word_and_keeps_cosine_similarity(indexed):
    conn, embedder = indexed
    query = "ShopEasy Pay in 4 interest-free payments"
    results = keyword_search(conn, query, embedder.embed_query(query), 5)
    assert results[0].id == "payments#shopeasy-pay-in-4"
    by_vector = {c.id: c.similarity for c in retrieve(conn, embedder.embed_query(query), 50)}
    assert all(c.similarity == pytest.approx(by_vector[c.id]) for c in results)


def test_keyword_search_with_only_stopwords_finds_nothing(indexed):
    conn, embedder = indexed
    assert keyword_search(conn, "what is the", embedder.embed_query("what is the"), 5) == []


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_retriever_modes(indexed, settings, mode):
    conn, embedder = indexed
    query = "Which countries do you ship to?"
    search = make_retriever(settings.model_copy(update={"retrieval_mode": mode}))
    results = search(conn, query, embedder.embed_query(query), 4)
    assert len(results) == 4
    if mode == "vector":
        assert results == retrieve(conn, embedder.embed_query(query), 4)
    assert "international-shipping#countries-we-ship-to" in [c.id for c in results]


class WordReranker:
    """Scores a text by how often it says `word`, and records what it was asked."""

    model = "fake-reranker"

    def __init__(self, word):
        self.word = word
        self.calls = []

    def rerank(self, query, texts):
        self.calls.append((query, texts))
        return [t.lower().count(self.word) for t in texts]


def test_hybrid_rerank_reorders_the_fused_candidates(indexed, settings):
    conn, embedder = indexed
    query = "How long do refunds take?"
    s = settings.model_copy(update={"retrieval_mode": "hybrid_rerank", "retrieval_candidates": 10})
    reranker = WordReranker("warranty")
    results = make_retriever(s, reranker)(conn, query, embedder.embed_query(query), 3)

    (asked, texts), = reranker.calls
    assert asked == query and 3 < len(texts) <= 20  # the fused candidates from both searches
    scores = [c.content.lower().count("warranty") for c in results]
    assert scores == sorted(scores, reverse=True) and scores[0] == max(t.lower().count("warranty") for t in texts)


def test_idk_gate_uses_the_best_similarity_not_the_first_chunk(settings):
    class NullConn:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    # Reranked: the best vector match is no longer first.
    reranked = [chunk("low", settings.min_similarity - 0.1), chunk("high", 0.8)]
    service = RagService(settings, FakeEmbedder(), FakeLLM(LLMResult("Answer [2].")), NullConn)
    service.retrieve = lambda conn, query, vec, k: reranked
    assert service.ask("question?").text != IDK_MESSAGE


@pytest.mark.rerank
def test_fastembed_scores_follow_input_order():
    pytest.importorskip("fastembed")
    from app.rag.rerank import FastembedReranker

    scores = FastembedReranker("Xenova/ms-marco-MiniLM-L-6-v2").rerank(
        "How many days do I have to return headphones?",
        ["We ship to Canada and Mexico.", "Most items can be returned within 30 days of delivery."])
    assert len(scores) == 2 and scores[1] > scores[0]
