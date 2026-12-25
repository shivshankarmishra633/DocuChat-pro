"""End-to-end RAG orchestration pipeline for DocuChat Pro."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple

from backend.bm25_retriever import BM25KeywordRetriever
from backend.chunking import TokenTextChunker
from backend.citation_handler import (
    CitationRecord,
    is_refusal_response,
    validate_and_finalize_citations,
)
from backend.config import REFUSAL_MESSAGE, Settings, get_settings
from backend.document_loader import DocumentLoadResult, load_pdf_from_bytes
from backend.embeddings import BGEEmbedder
from backend.hybrid_retriever import HybridRetriever
from backend.llm_client import LLMClientError, OpenAICompatibleClient
from backend.memory import ConversationMemory
from backend.prompt_templates import build_grounded_messages
from backend.query_rewriter import QueryRewriter
from backend.reranker import CrossEncoderReranker
from backend.security import SecurityValidationError
from backend.vector_store import ChromaVectorStore, RetrievedChunk


@dataclass
class IngestionReport:
    """Status report for a single uploaded PDF file."""

    filename: str
    status: str  # "indexed", "duplicate", "warning", "error"
    message: str
    total_pages: int = 0
    indexed_pages: int = 0
    chunks_created: int = 0
    doc_hash: str = ""


@dataclass
class RAGResponse:
    """Complete structured output from a DocuChat Pro query."""

    question: str
    standalone_query: str
    answer: str
    citations: List[CitationRecord] = field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    is_refusal: bool = False
    error: Optional[str] = None


class DocuChatPipeline:
    """Orchestrates PDF ingestion, hybrid retrieval, cross-encoder reranking, and grounded QA."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()

        self.chunker = TokenTextChunker(
            chunk_size_tokens=self.settings.chunk_size_tokens,
            chunk_overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        self.embedder = BGEEmbedder(
            model_name=self.settings.embedding_model,
            batch_size=self.settings.embedding_batch_size,
        )
        self.vector_store = ChromaVectorStore(
            persist_dir=self.settings.chroma_persist_dir,
            collection_name=self.settings.chroma_collection_name,
        )
        self.bm25_retriever = BM25KeywordRetriever()
        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_retriever=self.bm25_retriever,
            embedder=self.embedder,
            semantic_top_k=self.settings.semantic_top_k,
            bm25_top_k=self.settings.bm25_top_k,
            rrf_k=self.settings.rrf_k,
        )
        self.reranker = CrossEncoderReranker(model_name=self.settings.reranker_model)
        self.llm_client = self._build_llm_client()
        self.query_rewriter = QueryRewriter(llm_client=self.llm_client)

        # Synchronize in-memory BM25 index with persistent ChromaDB on startup
        self.sync_bm25_index()

    def _build_llm_client(self) -> Optional[OpenAICompatibleClient]:
        if not self.settings.is_llm_configured:
            return None
        return OpenAICompatibleClient(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url,
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )

    def update_settings(self, new_settings: Settings) -> None:
        """Apply updated runtime configuration without losing indexed documents."""
        self.settings = new_settings
        self.chunker = TokenTextChunker(
            chunk_size_tokens=self.settings.chunk_size_tokens,
            chunk_overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        self.embedder = BGEEmbedder(
            model_name=self.settings.embedding_model,
            batch_size=self.settings.embedding_batch_size,
        )
        self.hybrid_retriever.semantic_top_k = self.settings.semantic_top_k
        self.hybrid_retriever.bm25_top_k = self.settings.bm25_top_k
        self.hybrid_retriever.rrf_k = self.settings.rrf_k
        self.hybrid_retriever.embedder = self.embedder
        self.reranker = CrossEncoderReranker(model_name=self.settings.reranker_model)
        self.llm_client = self._build_llm_client()
        self.query_rewriter = QueryRewriter(llm_client=self.llm_client)

    def sync_bm25_index(self) -> None:
        """Rebuild the BM25 keyword index from all chunks stored in ChromaDB."""
        all_chunks = self.vector_store.get_all_chunks()
        self.bm25_retriever.build_index(all_chunks)

    def ingest_pdf(self, filename: str, file_bytes: bytes) -> IngestionReport:
        """Run full ingestion pipeline for one uploaded PDF file."""
        try:
            load_result: DocumentLoadResult = load_pdf_from_bytes(
                filename=filename,
                file_bytes=file_bytes,
                upload_dir=self.settings.upload_dir,
                max_file_size_mb=self.settings.max_file_size_mb,
                save_to_disk=True,
            )
        except SecurityValidationError as exc:
            return IngestionReport(
                filename=filename,
                status="error",
                message=str(exc),
            )
        except Exception as exc:
            return IngestionReport(
                filename=filename,
                status="error",
                message=f"Unexpected error reading '{filename}': {exc}",
            )

        if self.vector_store.document_exists(load_result.doc_hash):
            return IngestionReport(
                filename=load_result.filename,
                status="duplicate",
                message=(
                    f"'{load_result.filename}' is already indexed (duplicate SHA-256 hash detected). "
                    "Skipped re-ingestion."
                ),
                total_pages=load_result.total_pages,
                indexed_pages=load_result.extracted_pages,
                doc_hash=load_result.doc_hash,
            )

        if load_result.is_scanned_or_empty:
            return IngestionReport(
                filename=load_result.filename,
                status="warning",
                message=load_result.warning_message
                or f"'{load_result.filename}' has no extractable text.",
                total_pages=load_result.total_pages,
                indexed_pages=0,
                doc_hash=load_result.doc_hash,
            )

        chunks = self.chunker.chunk_pages(load_result.pages)
        if not chunks:
            return IngestionReport(
                filename=load_result.filename,
                status="warning",
                message=f"'{load_result.filename}' produced 0 text chunks after splitting.",
                total_pages=load_result.total_pages,
                indexed_pages=load_result.extracted_pages,
                doc_hash=load_result.doc_hash,
            )

        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        added_count = self.vector_store.add_chunks(chunks=chunks, embeddings=embeddings)
        self.sync_bm25_index()

        msg = (
            f"Indexed '{load_result.filename}' ({load_result.extracted_pages}/{load_result.total_pages} pages, "
            f"{added_count} chunks)."
        )
        if load_result.warning_message:
            msg += f" Note: {load_result.warning_message}"

        return IngestionReport(
            filename=load_result.filename,
            status="indexed",
            message=msg,
            total_pages=load_result.total_pages,
            indexed_pages=load_result.extracted_pages,
            chunks_created=added_count,
            doc_hash=load_result.doc_hash,
        )

    def retrieve_and_rerank(
        self,
        question: str,
        memory: Optional[ConversationMemory] = None,
        filename_filter: Optional[str] = None,
    ) -> Tuple[str, List[RetrievedChunk]]:
        """Rewrite follow-up question, run hybrid retrieval, rerank, and filter weak matches."""
        history = memory.get_recent_dialogue() if memory else []
        standalone_query = self.query_rewriter.rewrite(question=question, chat_history=history)

        if self.vector_store.count() == 0:
            return standalone_query, []

        candidates = self.hybrid_retriever.retrieve(
            query=standalone_query,
            top_k=max(self.settings.semantic_top_k, self.settings.bm25_top_k),
            filename_filter=filename_filter,
        )
        if not candidates:
            return standalone_query, []

        reranked = self.reranker.rerank(
            query=standalone_query,
            chunks=candidates,
            top_k=self.settings.rerank_top_k,
        )

        # Evidence sufficiency threshold check on cross-encoder logit score
        qualified = [
            ch
            for ch in reranked
            if ch.rerank_score is not None and ch.rerank_score >= self.settings.min_rerank_score
        ]
        return standalone_query, qualified

    def answer_question(
        self,
        question: str,
        memory: Optional[ConversationMemory] = None,
        filename_filter: Optional[str] = None,
    ) -> RAGResponse:
        """Execute the full synchronous RAG pipeline and return a verified RAGResponse."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return RAGResponse(
                question=question,
                standalone_query="",
                answer=REFUSAL_MESSAGE,
                is_refusal=True,
            )

        standalone_query, qualified_chunks = self.retrieve_and_rerank(
            question=cleaned_question,
            memory=memory,
            filename_filter=filename_filter,
        )

        # Retrieval evidence gate: refuse immediately if no documents or no sufficiently relevant chunks
        if not qualified_chunks:
            return RAGResponse(
                question=cleaned_question,
                standalone_query=standalone_query,
                answer=REFUSAL_MESSAGE,
                citations=[],
                retrieved_chunks=[],
                is_refusal=True,
            )

        if self.llm_client is None:
            return RAGResponse(
                question=cleaned_question,
                standalone_query=standalone_query,
                answer="",
                retrieved_chunks=qualified_chunks,
                error=(
                    "LLM API key is not configured. Set OPENAI_API_KEY in `.env` or enter your "
                    "API key in the Settings page."
                ),
            )

        messages = build_grounded_messages(question=standalone_query, chunks=qualified_chunks)
        try:
            raw_answer = self.llm_client.generate(messages=messages)
        except LLMClientError as exc:
            return RAGResponse(
                question=cleaned_question,
                standalone_query=standalone_query,
                answer="",
                retrieved_chunks=qualified_chunks,
                error=str(exc),
            )

        final_answer, citations = validate_and_finalize_citations(
            raw_answer=raw_answer,
            retrieved_chunks=qualified_chunks,
        )
        refusal_flag = is_refusal_response(final_answer)

        return RAGResponse(
            question=cleaned_question,
            standalone_query=standalone_query,
            answer=final_answer,
            citations=citations,
            retrieved_chunks=qualified_chunks,
            is_refusal=refusal_flag,
        )

    def stream_answer_question(
        self,
        question: str,
        memory: Optional[ConversationMemory] = None,
        filename_filter: Optional[str] = None,
    ) -> Tuple[str, List[RetrievedChunk], Generator[str, None, None]]:
        """Retrieve evidence and return a token generator for Streamlit streaming."""
        cleaned_question = question.strip()
        standalone_query, qualified_chunks = self.retrieve_and_rerank(
            question=cleaned_question,
            memory=memory,
            filename_filter=filename_filter,
        )

        if not qualified_chunks:
            def _refusal_gen() -> Generator[str, None, None]:
                yield REFUSAL_MESSAGE

            return standalone_query, [], _refusal_gen()

        if self.llm_client is None:
            raise LLMClientError(
                "LLM API key is not configured. Set OPENAI_API_KEY in `.env` or enter your "
                "API key in the Settings page."
            )

        messages = build_grounded_messages(question=standalone_query, chunks=qualified_chunks)
        token_stream = self.llm_client.stream_generate(messages=messages)
        return standalone_query, qualified_chunks, token_stream

    def get_index_stats(self) -> Dict[str, Any]:
        """Return summary statistics for the dashboard."""
        docs = self.vector_store.list_documents()
        total_chunks = self.vector_store.count()
        total_pages = sum(d["indexed_pages"] for d in docs)
        return {
            "document_count": len(docs),
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "documents": docs,
        }

    def delete_document(self, doc_hash: str) -> int:
        """Delete a single indexed PDF and resync BM25."""
        deleted = self.vector_store.delete_document(doc_hash)
        self.sync_bm25_index()
        return deleted

    def clear_all_documents(self) -> None:
        """Wipe ChromaDB collection and reset BM25 index."""
        self.vector_store.clear_index()
        self.bm25_retriever.clear()
