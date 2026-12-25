"""PDF extraction and cleaning using PyMuPDF (fitz)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

import fitz  # PyMuPDF

from backend.security import (
    SecurityValidationError,
    resolve_safe_upload_path,
    validate_pdf_bytes,
)


@dataclass
class PageContent:
    """Extracted text and metadata from a single PDF page."""

    filename: str
    page_number: int  # 1-based original page number
    text: str
    doc_hash: str
    char_count: int = 0

    def __post_init__(self) -> None:
        self.char_count = len(self.text)


@dataclass
class DocumentLoadResult:
    """Outcome of loading and validating a single uploaded PDF."""

    filename: str
    doc_hash: str
    total_pages: int
    extracted_pages: int
    empty_pages: List[int] = field(default_factory=list)
    pages: List[PageContent] = field(default_factory=list)
    is_scanned_or_empty: bool = False
    warning_message: Optional[str] = None
    saved_path: Optional[str] = None


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace, fix hyphenated line breaks, and remove noisy control chars."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and non-printable characters except newline and tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Rejoin words hyphenated across line breaks (e.g., "infor-\nmation" -> "information")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    # Collapse excessive spaces/tabs on the same line
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3 or more consecutive newlines into 2 newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf_from_bytes(
    filename: str,
    file_bytes: bytes,
    upload_dir: str = "data/uploads",
    max_file_size_mb: int = 25,
    save_to_disk: bool = True,
) -> DocumentLoadResult:
    """Validate and extract page-by-page text from a PDF byte payload using PyMuPDF.

    Preserves the sanitized PDF filename and 1-based original page numbers.
    Detects image-only/scanned PDFs where no selectable text layer exists.
    """
    safe_filename, doc_hash = validate_pdf_bytes(
        filename=filename,
        file_bytes=file_bytes,
        max_file_size_mb=max_file_size_mb,
    )

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise SecurityValidationError(
            f"Failed to parse '{safe_filename}'. The PDF may be corrupted or encrypted: {exc}"
        ) from exc

    if doc.is_encrypted:
        doc.close()
        raise SecurityValidationError(
            f"PDF '{safe_filename}' is password-protected/encrypted and cannot be processed."
        )

    total_pages = len(doc)
    if total_pages == 0:
        doc.close()
        raise SecurityValidationError(f"PDF '{safe_filename}' contains 0 pages.")

    pages: List[PageContent] = []
    empty_pages: List[int] = []
    image_count = 0

    for page_idx in range(total_pages):
        page_num = page_idx + 1  # Strict 1-based indexing
        page = doc[page_idx]
        image_count += len(page.get_images(full=False))
        raw_text = page.get_text("text")
        cleaned = clean_extracted_text(raw_text)

        if not cleaned:
            empty_pages.append(page_num)
            continue

        pages.append(
            PageContent(
                filename=safe_filename,
                page_number=page_num,
                text=cleaned,
                doc_hash=doc_hash,
            )
        )

    doc.close()

    total_chars = sum(p.char_count for p in pages)
    is_scanned_or_empty = len(pages) == 0 or total_chars < 30

    warning_message: Optional[str] = None
    if is_scanned_or_empty:
        if image_count > 0:
            warning_message = (
                f"'{safe_filename}' appears to be an image-only or scanned PDF "
                f"({image_count} embedded image(s), {total_chars} extractable characters). "
                "DocuChat Pro uses native PDF text extraction (PyMuPDF) and does not include "
                "built-in OCR; please run OCR (e.g., Tesseract/Adobe OCR) on this file before uploading."
            )
        else:
            warning_message = (
                f"'{safe_filename}' contains no extractable text across {total_pages} page(s)."
            )
    elif empty_pages:
        warning_message = (
            f"'{safe_filename}': skipped {len(empty_pages)} empty/image-only page(s): "
            f"{empty_pages[:10]}{'...' if len(empty_pages) > 10 else ''}."
        )

    saved_path: Optional[str] = None
    if save_to_disk and not is_scanned_or_empty:
        target_path = resolve_safe_upload_path(upload_dir, safe_filename)
        target_path.write_bytes(file_bytes)
        saved_path = str(target_path)

    return DocumentLoadResult(
        filename=safe_filename,
        doc_hash=doc_hash,
        total_pages=total_pages,
        extracted_pages=len(pages),
        empty_pages=empty_pages,
        pages=pages,
        is_scanned_or_empty=is_scanned_or_empty,
        warning_message=warning_message,
        saved_path=saved_path,
    )
