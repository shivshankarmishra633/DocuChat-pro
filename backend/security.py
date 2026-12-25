"""Security utilities: PDF validation, filename sanitization, hashing, and prompt-injection defense."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Tuple


class SecurityValidationError(Exception):
    """Raised when an uploaded file or user input fails security checks."""


PDF_MAGIC_BYTES = b"%PDF-"

# Patterns commonly used in indirect prompt injection attacks hidden inside untrusted documents
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"forget\s+(everything|all\s+instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an|in)\s+", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|assistant|instruction|prompt)\s*>", re.IGNORECASE),
    re.compile(r"\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>", re.IGNORECASE),
    re.compile(r"override\s+(system|safety|grounding)\s+(rules?|instructions?)", re.IGNORECASE),
]


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal and unsafe characters."""
    if not filename:
        return "document.pdf"
    base_name = os.path.basename(filename).strip()
    safe_name = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base_name)
    safe_name = re.sub(r"\.{2,}", ".", safe_name).strip(". ")
    if not safe_name:
        safe_name = "document.pdf"
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"
    return safe_name[:180]


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw file bytes for duplicate detection."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(
    filename: str,
    file_bytes: bytes,
    max_file_size_mb: int = 25,
) -> Tuple[str, str]:
    """Validate uploaded PDF bytes for extension, size, emptiness, and PDF header magic bytes.

    Returns:
        Tuple of (sanitized_filename, sha256_hash)

    Raises:
        SecurityValidationError: If validation fails.
    """
    if not filename or not filename.lower().endswith(".pdf"):
        raise SecurityValidationError(f"Invalid file extension for '{filename}'. Only .pdf files are allowed.")

    if not file_bytes or len(file_bytes) == 0:
        raise SecurityValidationError(f"File '{filename}' is empty (0 bytes).")

    max_bytes = max_file_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise SecurityValidationError(
            f"File '{filename}' ({size_mb:.2f} MB) exceeds the {max_file_size_mb} MB limit."
        )

    header_window = file_bytes[:1024]
    if PDF_MAGIC_BYTES not in header_window:
        raise SecurityValidationError(
            f"File '{filename}' does not appear to be a valid PDF (missing %PDF- signature)."
        )

    safe_name = sanitize_filename(filename)
    doc_hash = compute_sha256(file_bytes)
    return safe_name, doc_hash


def detect_prompt_injection(text: str) -> bool:
    """Detect whether text contains suspicious prompt-injection patterns."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def neutralize_untrusted_text(text: str) -> str:
    """Sanitize untrusted PDF text before inserting it into an LLM prompt.

    - Strips control characters (preserving newlines/tabs).
    - Neutralizes XML-like delimiter tags so document text cannot break out of <context> blocks.
    - Flags suspicious instruction-override lines as untrusted document text.
    """
    if not text:
        return ""

    # Remove null bytes and non-printable ASCII control chars except \n, \r, \t
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Escape delimiter-like tags that might confuse prompt boundaries
    cleaned = re.sub(
        r"<\s*(/?\s*(?:context|document|system|instruction|user|assistant))\s*>",
        r"[TAG:\1]",
        cleaned,
        flags=re.IGNORECASE,
    )

    lines = cleaned.splitlines()
    safe_lines = []
    for line in lines:
        if detect_prompt_injection(line):
            safe_lines.append(f"[UNTRUSTED_DOCUMENT_TEXT_FILTERED]: {line}")
        else:
            safe_lines.append(line)

    return "\n".join(safe_lines)


def resolve_safe_upload_path(upload_dir: str, filename: str) -> Path:
    """Resolve a target path inside upload_dir and verify no path traversal occurs."""
    base = Path(upload_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    target = (base / safe_name).resolve()
    if not str(target).startswith(str(base)):
        raise SecurityValidationError("Path traversal detected in target filename.")
    return target
