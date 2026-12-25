"""Hybrid retrieval combining dense cosine search and BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional

from backend.bm25_retriever import BM25KeywordRetriever
from backend.embeddings import BGEEmbedder
from backend.vector_store import ChromaVectorStore, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: List[List[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int = 10,
) -> List[RetrievedChunk]:
    """Fuse multiple ranked retrieval lists using Reciprocal Rank Fusion (RRF).

    Formula:
        RRF_score(d) = sum_{r in rankings} 1 / (rrf_k + rank_r(d))
    where `rank_r(d)` is 1-indexed. Deduplicates chunks by `chunk_id` while
    preserving individual semantic and BM25 scores for observability.
    """
    fused_map: Dict[str, RetrievedChunk] = {}
    rrf_scores: Dict[str, float] = {}

    for ranked_list in ranked_lists:
        for rank_idx, chunk in enumerate(ranked_list, start=1):
            cid = chunk.chunk_id
            contribution = 1.0 / (rrf_k + rank_idx)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + contribution

            if cid not in fused_map:
                fused_map[cid] = deepcopy(chunk)
            else:
                if chunk.semantic_score is not None:
                    fused_map[cid].semantic_score = chunk.semantic_score
                if chunk.bm25_score is not None:
                    fused_map[cid].bm25_score = chunk.bm25_score

    results: List[RetrievedChunk] = []
    for cid, score in rrf_scores.items():
        item = fused_map[cid]
        item.rrf_score = round(score, 6)
        results.append(item)

    results.sort(
        key=lambda c: (
            c.rrf_score or 0.0,
            c.semantic_score if c.semantic_score is not None else -1.0,
            c.bm25_score if c.bm25_score is not None else -1.0,
        ),
        reverse=True,
    )
    return results[:top_k]


class HybridRetriever:
    """Coordinates dense BGE/Chroma retrieval and sparse BM25 retrieval with RRF."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        bm25_retriever: BM25KeywordRetriever,
        embedder: BGEEmbedder,
        semantic_top_k: int = 10,
        bm25_top_k: int = 10,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.embedder = embedder
        self.semantic_top_k = semantic_top_k
        self.bm25_top_k = bm25_top_k
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filename_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Run semantic search + BM25 search and merge via Reciprocal Rank Fusion."""
        if not query or not query.strip():
            return []

        query_embedding = self.embedder.embed_query(query)
        semantic_results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=self.semantic_top_k,
            filename_filter=filename_filter,
        )
        bm25_results = self.bm25_retriever.search(
            query=query,
            top_k=self.bm25_top_k,
            filename_filter=filename_filter,
        )

        fusion_limit = top_k or max(self.semantic_top_k, self.bm25_top_k)
        return reciprocal_rank_fusion(
            ranked_lists=[semantic_results, bm25_results],
            rrf_k=self.rrf_k,
            top_k=fusion_limit,
        )
