"""Persistent ChromaDB vector store configured for cosine similarity search."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.chunking import DocumentChunk


@dataclass
class RetrievedChunk:
    """Unified representation of a retrieved document chunk across retrievers."""

    chunk_id: str
    text: str
    filename: str
    page_number: int
    doc_hash: str
    chunk_index: int = 0
    semantic_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class ChromaVectorStore:
    """Manages persistent ChromaDB storage, cosine similarity search, and deduplication."""

    def __init__(
        self,
        persist_dir: str = "data/chroma",
        collection_name: str = "docuchat_pro_chunks",
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> int:
        """Insert document chunks and their precomputed embeddings into ChromaDB."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "filename": c.filename,
                "page_number": int(c.page_number),
                "chunk_index": int(c.chunk_index),
                "doc_hash": c.doc_hash,
                "token_count": int(c.token_count),
            }
            for c in chunks
        ]

        # Upsert prevents errors if a retry occurs on the same chunk IDs
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filename_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Run cosine similarity search against ChromaDB and return ranked RetrievedChunks."""
        total_count = self.collection.count()
        if total_count == 0:
            return []

        n_results = min(top_k, total_count)
        where_clause: Optional[Dict[str, Any]] = (
            {"filename": filename_filter} if filename_filter else None
        )

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved: List[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, distances):
            # In Chroma cosine space, distance = 1 - cosine_similarity
            cosine_sim = max(-1.0, min(1.0, 1.0 - float(dist)))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=text,
                    filename=str(meta.get("filename", "unknown.pdf")),
                    page_number=int(meta.get("page_number", 1)),
                    doc_hash=str(meta.get("doc_hash", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    semantic_score=round(cosine_sim, 6),
                )
            )
        return retrieved

    def get_all_chunks(self) -> List[RetrievedChunk]:
        """Fetch all stored chunks and metadata (used to rebuild the BM25 index on startup)."""
        total_count = self.collection.count()
        if total_count == 0:
            return []

        results = self.collection.get(include=["documents", "metadatas"])
        ids = results.get("ids", [])
        docs = results.get("documents", [])
        metas = results.get("metadatas", [])

        chunks: List[RetrievedChunk] = []
        for cid, text, meta in zip(ids, docs, metas):
            chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=text,
                    filename=str(meta.get("filename", "unknown.pdf")),
                    page_number=int(meta.get("page_number", 1)),
                    doc_hash=str(meta.get("doc_hash", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                )
            )
        return chunks

    def document_exists(self, doc_hash: str) -> bool:
        """Check whether a document with the given SHA-256 hash is already indexed."""
        if not doc_hash or self.collection.count() == 0:
            return False
        res = self.collection.get(where={"doc_hash": doc_hash}, limit=1, include=[])
        return len(res.get("ids", [])) > 0

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return summary metadata for every indexed PDF document."""
        all_chunks = self.get_all_chunks()
        docs_map: Dict[str, Dict[str, Any]] = {}

        for ch in all_chunks:
            key = ch.doc_hash or ch.filename
            if key not in docs_map:
                docs_map[key] = {
                    "filename": ch.filename,
                    "doc_hash": ch.doc_hash,
                    "chunk_count": 0,
                    "pages": set(),
                }
            docs_map[key]["chunk_count"] += 1
            docs_map[key]["pages"].add(ch.page_number)

        summaries: List[Dict[str, Any]] = []
        for entry in docs_map.values():
            pages_sorted = sorted(entry["pages"])
            summaries.append(
                {
                    "filename": entry["filename"],
                    "doc_hash": entry["doc_hash"],
                    "chunk_count": entry["chunk_count"],
                    "indexed_pages": len(pages_sorted),
                    "page_range": (
                        f"{pages_sorted[0]}-{pages_sorted[-1]}" if pages_sorted else "N/A"
                    ),
                }
            )
        return sorted(summaries, key=lambda x: x["filename"].lower())

    def delete_document(self, doc_hash: str) -> int:
        """Delete all chunks belonging to a specific document hash."""
        if not doc_hash or self.collection.count() == 0:
            return 0
        existing = self.collection.get(where={"doc_hash": doc_hash}, include=[])
        ids = existing.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def clear_index(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self._get_or_create_collection()

    def count(self) -> int:
        """Return total number of indexed chunks."""
        return self.collection.count()
