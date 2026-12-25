"""Unit tests for BM25 keyword retrieval, Reciprocal Rank Fusion, and ChromaDB store."""

from __future__ import annotations

from backend.bm25_retriever import BM25KeywordRetriever
from backend.chunking import DocumentChunk
from backend.hybrid_retriever import reciprocal_rank_fusion
from backend.vector_store import ChromaVectorStore, RetrievedChunk


def test_bm25_retriever_ranks_exact_keyword_matches() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            text="Quarterly EBITDA increased by 18 percent in North America.",
            filename="finance.pdf",
            page_number=2,
            doc_hash="hash1",
        ),
        RetrievedChunk(
            chunk_id="c2",
            text="Employee vacation policy requires two weeks advance notice.",
            filename="hr.pdf",
            page_number=5,
            doc_hash="hash2",
        ),
    ]

    retriever = BM25KeywordRetriever()
    retriever.build_index(chunks)
    results = retriever.search("EBITDA North America", top_k=2)

    assert len(results) == 1
    assert results[0].chunk_id == "c1"
    assert results[0].bm25_score is not None and results[0].bm25_score > 0


def test_reciprocal_rank_fusion_deduplicates_and_merges_scores() -> None:
    sem_list = [
        RetrievedChunk(
            chunk_id="c1",
            text="Chunk 1",
            filename="a.pdf",
            page_number=1,
            doc_hash="h1",
            semantic_score=0.88,
        ),
        RetrievedChunk(
            chunk_id="c2",
            text="Chunk 2",
            filename="a.pdf",
            page_number=2,
            doc_hash="h1",
            semantic_score=0.75,
        ),
    ]
    bm25_list = [
        RetrievedChunk(
            chunk_id="c2",
            text="Chunk 2",
            filename="a.pdf",
            page_number=2,
            doc_hash="h1",
            bm25_score=4.2,
        ),
        RetrievedChunk(
            chunk_id="c3",
            text="Chunk 3",
            filename="b.pdf",
            page_number=1,
            doc_hash="h2",
            bm25_score=3.1,
        ),
    ]

    fused = reciprocal_rank_fusion([sem_list, bm25_list], rrf_k=60, top_k=5)
    ids = [c.chunk_id for c in fused]

    # c2 appears in both lists (rank 2 + rank 1), so it must rank #1 after RRF
    assert ids[0] == "c2"
    assert len(ids) == 3  # Deduplicated
    assert fused[0].semantic_score == 0.75
    assert fused[0].bm25_score == 4.2


def test_chroma_vector_store_crud_and_deduplication(tmp_path) -> None:
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "chroma_test"),
        collection_name="test_collection",
    )
    chunk = DocumentChunk(
        chunk_id="doc1_p1_c0",
        text="Zero-trust architecture mandates continuous verification.",
        filename="security.pdf",
        page_number=1,
        chunk_index=0,
        doc_hash="sha256_security_doc",
        token_count=8,
    )
    embedding = [0.1] * 384

    assert store.document_exists("sha256_security_doc") is False
    store.add_chunks([chunk], [embedding])
    assert store.document_exists("sha256_security_doc") is True
    assert store.count() == 1

    hits = store.similarity_search(query_embedding=embedding, top_k=1)
    assert len(hits) == 1
    assert hits[0].filename == "security.pdf"
    assert hits[0].page_number == 1

    store.clear_index()
    assert store.count() == 0
