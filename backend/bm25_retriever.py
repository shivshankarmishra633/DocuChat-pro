"""BM25 lexical keyword retrieval using rank-bm25."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import List, Optional

from rank_bm25 import BM25Okapi

from backend.vector_store import RetrievedChunk

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-_'][A-Za-z0-9]+)*")


def tokenize_for_bm25(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer preserving hyphenated/underscored technical terms."""
    if not text:
        return []
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


class BM25KeywordRetriever:
    """In-memory BM25Okapi keyword index synchronized with ChromaDB chunks."""

    def __init__(self) -> None:
        self._chunks: List[RetrievedChunk] = []
        self._tokenized_corpus: List[List[str]] = []
        self._bm25: Optional[BM25Okapi] = None

    @property
    def is_ready(self) -> bool:
        return self._bm25 is not None and len(self._chunks) > 0

    def build_index(self, chunks: List[RetrievedChunk]) -> None:
        """Rebuild the BM25 index from the complete list of stored chunks."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._tokenized_corpus = []
            self._bm25 = None
            return

        self._tokenized_corpus = [tokenize_for_bm25(c.text) for c in self._chunks]
        # Ensure at least one token per document to avoid ZeroDivisionError in edge cases
        safe_corpus = [tokens if tokens else ["__empty__"] for tokens in self._tokenized_corpus]
        self._bm25 = BM25Okapi(safe_corpus)

    def clear(self) -> None:
        """Clear the in-memory BM25 index."""
        self._chunks = []
        self._tokenized_corpus = []
        self._bm25 = None

    def search(
        self,
        query: str,
        top_k: int = 10,
        filename_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Return top-k chunks ranked by BM25 score."""
        if not self.is_ready or not query or not query.strip():
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        assert self._bm25 is not None
        scores = self._bm25.get_scores(query_tokens)

        scored_indices = []
        for idx, score in enumerate(scores):
            if score <= 0.0:
                continue
            chunk = self._chunks[idx]
            if filename_filter and chunk.filename != filename_filter:
                continue
            scored_indices.append((idx, float(score)))

        scored_indices.sort(key=lambda pair: pair[1], reverse=True)

        results: List[RetrievedChunk] = []
        for idx, score in scored_indices[:top_k]:
            item = deepcopy(self._chunks[idx])
            item.bm25_score = round(score, 6)
            results.append(item)

        return results
