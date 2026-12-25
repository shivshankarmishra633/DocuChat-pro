"""Embedding generation using BAAI/bge-small-en-v1.5 with caching and BGE query prefixes."""

from __future__ import annotations

from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

# Official BGE v1.5 retrieval query instruction recommended by BAAI
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str = "BAAI/bge-small-en-v1.5") -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model in memory."""
    return SentenceTransformer(model_name)


class BGEEmbedder:
    """Wrapper around BAAI/bge-small-en-v1.5 for normalized passage and query embeddings."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = load_embedding_model(self.model_name)
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate normalized dense embeddings for document chunks in batches.

        Note: Per BAAI BGE guidelines, passages are encoded WITHOUT query instructions.
        """
        if not texts:
            return []

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> List[float]:
        """Generate a normalized dense embedding for a retrieval query.

        Applies the official BGE retrieval instruction prefix when using BGE models.
        """
        cleaned_query = query.strip()
        if "bge" in self.model_name.lower():
            formatted_query = f"{BGE_QUERY_INSTRUCTION}{cleaned_query}"
        else:
            formatted_query = cleaned_query

        vector = self.model.encode(
            formatted_query,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return np.asarray(vector, dtype=np.float32).tolist()
