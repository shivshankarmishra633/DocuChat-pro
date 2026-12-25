"""Unit tests for PDF loading, security validation, and token-aware chunking."""

from __future__ import annotations

import fitz
import pytest

from backend.chunking import TokenTextChunker
from backend.document_loader import PageContent, load_pdf_from_bytes
from backend.security import SecurityValidationError, sanitize_filename


def _build_in_memory_pdf(page_texts: list[str]) -> bytes:
    """Create a valid multi-page PDF in memory using PyMuPDF."""
    doc = fitz.open()
    for txt in page_texts:
        page = doc.new_page()
        if txt:
            page.insert_text((72, 72), txt)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_sanitize_filename_prevents_traversal() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert sanitize_filename("quarterly report (final)!.pdf") == "quarterly report _final_.pdf"


def test_load_pdf_preserves_1_based_page_numbers_and_skips_empty(tmp_path) -> None:
    pdf_bytes = _build_in_memory_pdf(
        [
            "Page one financial overview and revenue breakdown.",
            "",  # Empty page 2
            "Page three risk factors and compliance notes.",
        ]
    )
    result = load_pdf_from_bytes(
        filename="annual_report.pdf",
        file_bytes=pdf_bytes,
        upload_dir=str(tmp_path),
        save_to_disk=True,
    )

    assert result.filename == "annual_report.pdf"
    assert result.total_pages == 3
    assert result.extracted_pages == 2
    assert result.empty_pages == [2]
    assert [p.page_number for p in result.pages] == [1, 3]
    assert not result.is_scanned_or_empty


def test_load_pdf_detects_scanned_or_empty_pdf(tmp_path) -> None:
    pdf_bytes = _build_in_memory_pdf(["", ""])
    result = load_pdf_from_bytes(
        filename="scanned_scan.pdf",
        file_bytes=pdf_bytes,
        upload_dir=str(tmp_path),
        save_to_disk=False,
    )
    assert result.is_scanned_or_empty is True
    assert result.warning_message is not None


def test_invalid_pdf_bytes_rejected() -> None:
    with pytest.raises(SecurityValidationError):
        load_pdf_from_bytes(
            filename="fake.pdf",
            file_bytes=b"Not a real PDF header",
            save_to_disk=False,
        )


def test_token_chunker_preserves_metadata_and_respects_token_limit() -> None:
    long_text = " ".join([f"tokenword{i}" for i in range(600)])
    pages = [
        PageContent(
            filename="policy.pdf",
            page_number=4,
            text=long_text,
            doc_hash="abcdef1234567890",
        )
    ]

    chunker = TokenTextChunker(chunk_size_tokens=120, chunk_overlap_tokens=20)
    chunks = chunker.chunk_pages(pages)

    assert len(chunks) >= 4
    for idx, ch in enumerate(chunks):
        assert ch.filename == "policy.pdf"
        assert ch.page_number == 4
        assert ch.chunk_index == idx
        assert ch.token_count <= 120
        assert ch.metadata["page_number"] == 4
