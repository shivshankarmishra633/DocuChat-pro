"""Token-aware text chunking using LangChain splitters while preserving page metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.document_loader import PageContent


@dataclass
class DocumentChunk:
    """A single chunk of PDF text with full provenance metadata."""

    chunk_id: str
    text: str
    filename: str
    page_number: int  # 1-based source PDF page number
    chunk_index: int  # 0-based index within the page
    doc_hash: str
    token_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.metadata = {
            "chunk_id": self.chunk_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "doc_hash": self.doc_hash,
            "token_count": self.token_count,
        }


class TokenTextChunker:
    """Splits PageContent objects into token-measured chunks using LangChain.

    Measurement Unit:
        Explicitly measures **tokens** via `tiktoken` (`cl100k_base` encoding) passed
        as the `length_function` to LangChain's `RecursiveCharacterTextSplitter`.
        Splitting happens strictly within each page so original 1-based page numbers
        are never merged or lost across page boundaries.
    """

    def __init__(
        self,
        chunk_size_tokens: int = 500,
        chunk_overlap_tokens: int = 75,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if chunk_size_tokens <= 0:
            raise ValueError("chunk_size_tokens must be a positive integer.")
        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be >= 0 and strictly less than chunk_size_tokens."
            )

        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.encoding = tiktoken.get_encoding(encoding_name)

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size_tokens,
            chunk_overlap=self.chunk_overlap_tokens,
            length_function=self.count_tokens,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            keep_separator=True,
        )

    def count_tokens(self, text: str) -> int:
        """Return exact token count for a string."""
        if not text:
            return 0
        return len(self.encoding.encode(text, disallowed_special=()))

    def chunk_pages(self, pages: List[PageContent]) -> List[DocumentChunk]:
        """Split a list of PageContent items into DocumentChunk items."""
        all_chunks: List[DocumentChunk] = []

        for page in pages:
            if not page.text or not page.text.strip():
                continue

            raw_splits = self.splitter.split_text(page.text)
            for idx, split_text in enumerate(raw_splits):
                cleaned_split = split_text.strip()
                if not cleaned_split:
                    continue

                chunk_id = f"{page.doc_hash[:12]}_p{page.page_number}_c{idx}"
                token_count = self.count_tokens(cleaned_split)

                all_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=cleaned_split,
                        filename=page.filename,
                        page_number=page.page_number,
                        chunk_index=idx,
                        doc_hash=page.doc_hash,
                        token_count=token_count,
                    )
                )

        return all_chunks
