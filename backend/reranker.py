"""Cross-encoder reranking using cross-encoder/ms-marco-MiniLM-L-6-v2."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from typing import List

from sentence_transformers import CrossEncoder

from backend.vector_store import RetrievedChunk


@lru_cache(maxsize=2)
def load_cross_encoder(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> CrossEncoder:
    """Load and cache the CrossEncoder model in memory."""
    return CrossEncoder(model_name)


class CrossEncoderReranker:
    """Reranks candidate chunks by jointly scoring (query, passage) pairs.

    Important Note on Scores:
        `ms-marco-MiniLM-L-6-v2` outputs raw unbounded logits (typically ranging
        from roughly -11 to +11). Positive logits indicate strong relevance, while
        negative logits indicate lower relevance. Raw logits are NOT calibrated
        probabilities.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = load_cross_encoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        """Score each (query, chunk.text) pair and return the top_k most relevant chunks."""
        if not chunks or not query or not query.strip():
            return []

        pairs = [(query.strip(), chunk.text) for chunk in chunks]
        raw_scores = self.model.predict(pairs, show_progress_bar=False)

        reranked: List[RetrievedChunk] = []
        for chunk, score in zip(chunks, raw_scores):
            item = deepcopy(chunk)
            item.rerank_score = round(float(score), 6)
            reranked.append(item)

        reranked.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else -1e9, reverse=True)
        return reranked[:top_k]
