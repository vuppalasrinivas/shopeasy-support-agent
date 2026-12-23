"""Embedding backends with mocked transports: no network."""

import json

import httpx
import pytest

from app.rag.embeddings import OllamaEmbedder, VoyageEmbedder


def mock_client(handler, base_url="http://test"):
    return httpx.Client(base_url=base_url, transport=httpx.MockTransport(handler))


def test_ollama_uses_separate_query_and_document_prefixes():
    inputs = []

    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/api/embed"
        assert body["model"] == "embed-model"
        inputs.append(body["input"])
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]] * len(body["input"])})

    e = OllamaEmbedder("embed-model", 3, "search_query: ", "search_document: ", mock_client(handler))

    assert e.embed_documents(["doc a", "doc b"]) == [[0.1, 0.2, 0.3]] * 2
    assert e.embed_query("can I return it?") == [0.1, 0.2, 0.3]
    assert inputs == [["search_document: doc a", "search_document: doc b"],
                      ["search_query: can I return it?"]]


def test_ollama_batches_large_inputs():
    sizes = []

    def handler(request):
        n = len(json.loads(request.content)["input"])
        sizes.append(n)
        return httpx.Response(200, json={"embeddings": [[1.0]] * n})

    e = OllamaEmbedder("m", 1, "", "", mock_client(handler))
    assert len(e.embed_documents(["x"] * 70)) == 70
    assert sizes == [32, 32, 6]


def test_wrong_dimension_is_a_clear_error():
    handler = lambda r: httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})
    e = OllamaEmbedder("small-model", 1024, "", "", mock_client(handler))
    with pytest.raises(ValueError, match="small-model returned 2 dimensions, config expects 1024"):
        e.embed_query("q")


def test_voyage_request_and_index_order():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        # The API may return items in any order; we sort by "index".
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]})

    e = VoyageEmbedder("voyage-4", 2, "key123", "http://test/v1/embeddings", mock_client(handler))

    assert e.embed_documents(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert seen["auth"] == "Bearer key123"
    assert seen["body"] == {"input": ["a", "b"], "model": "voyage-4",
                            "input_type": "document", "output_dimension": 2}


def test_voyage_without_key_fails_before_calling_api():
    def handler(request):
        raise AssertionError("should not be called")

    e = VoyageEmbedder("voyage-4", 2, None, "http://test/v1/embeddings", mock_client(handler))
    with pytest.raises(RuntimeError, match="VOYAGE_API_KEY"):
        e.embed_query("q")
