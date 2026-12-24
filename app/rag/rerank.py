"""Cross-encoder reranking (Phase 8), for RETRIEVAL_MODE=hybrid_rerank.

A cross-encoder reads the question and one chunk together and scores how well they match,
which is more accurate than comparing two separately made embeddings, but too slow to run
over every chunk. So it only reorders the ~20 candidates hybrid search found.

Runs locally with fastembed (ONNX Runtime, no PyTorch). It is an optional dependency:
    pip install -e ".[rerank]"
The model (~80 MB) downloads on first use.
"""

from functools import lru_cache
from typing import Protocol


class Reranker(Protocol):
    model: str

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text, in the order given; higher is more relevant."""
        ...


class FastembedReranker:
    def __init__(self, model_name: str):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as e:
            raise RuntimeError('RETRIEVAL_MODE=hybrid_rerank needs fastembed: pip install -e ".[rerank]"') from e
        self.model = model_name
        self.encoder = TextCrossEncoder(model_name=model_name)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        return [float(score) for score in self.encoder.rerank(query, texts)]


@lru_cache
def load_reranker(model_name: str) -> Reranker:
    """Loaded once per process: loading the model takes much longer than scoring."""
    return FastembedReranker(model_name)
