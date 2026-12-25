"""Integration-style unit tests for DocuChatPipeline with mocked heavy models/LLM."""

from __future__ import annotations

from unittest.mock import MagicMock

import fitz

from backend.config import REFUSAL_MESSAGE, Settings
from backend.memory import ConversationMemory
from backend.rag_pipeline import DocuChatPipeline


def _create_sample_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_end_to_end_pipeline_with_stubbed_models(tmp_path) -> None:
    settings = Settings(
        openai_api_key="test-key",
        upload_dir=str(tmp_path / "uploads"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="test_rag_pipe",
        min_rerank_score=-5.0,
    )
    pipeline = DocuChatPipeline(settings=settings)

    # Stub embedder, reranker, and LLM client so tests run fast and offline
    pipeline.embedder.embed_documents = MagicMock(  # type: ignore[method-assign]
        side_effect=lambda texts: [[0.5] * 8 for _ in texts]
    )
    pipeline.embedder.embed_query = MagicMock(return_value=[0.5] * 8)  # type: ignore[method-assign]

    def _fake_rerank(query, chunks, top_k=5):
        for ch in chunks:
            ch.rerank_score = 4.25
        return chunks[:top_k]

    pipeline.reranker.rerank = MagicMock(side_effect=_fake_rerank)  # type: ignore[method-assign]
    pipeline.llm_client = MagicMock()
    pipeline.llm_client.generate = MagicMock(
        return_value="Project Helios launches in Q4 2026 [Source: roadmap.pdf, Page 1]."
    )
    pipeline.query_rewriter.llm_client = pipeline.llm_client

    pdf_bytes = _create_sample_pdf_bytes(
        "Project Helios is scheduled to launch in Q4 2026 across all enterprise regions."
    )

    # 1. Ingest PDF
    report = pipeline.ingest_pdf("roadmap.pdf", pdf_bytes)
    assert report.status == "indexed"
    assert report.chunks_created == 1

    # 2. Duplicate upload detection
    dup_report = pipeline.ingest_pdf("roadmap.pdf", pdf_bytes)
    assert dup_report.status == "duplicate"

    # 3. Grounded question answering
    memory = ConversationMemory(max_turns=4)
    response = pipeline.answer_question("When does Project Helios launch?", memory=memory)
    assert response.is_refusal is False
    assert "Q4 2026" in response.answer
    assert len(response.citations) == 1
    assert response.citations[0].filename == "roadmap.pdf"
    assert response.citations[0].page_number == 1


def test_pipeline_returns_exact_refusal_when_no_documents_indexed(tmp_path) -> None:
    settings = Settings(
        openai_api_key="test-key",
        upload_dir=str(tmp_path / "uploads"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="empty_rag_pipe",
    )
    pipeline = DocuChatPipeline(settings=settings)
    response = pipeline.answer_question("What is the company stock price?")
    assert response.is_refusal is True
    assert response.answer == REFUSAL_MESSAGE
