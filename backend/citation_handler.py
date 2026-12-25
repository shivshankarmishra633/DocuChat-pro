"""Citation verification, extraction, and formatting against retrieved PDF chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from backend.config import REFUSAL_MESSAGE
from backend.vector_store import RetrievedChunk

CITATION_REGEX = re.compile(
    r"\[Source:\s*([^,\]]+?)\s*,\s*Page\s*(\d+)\s*\]",
    re.IGNORECASE,
)


@dataclass
class CitationRecord:
    """Verified source citation pointing to an exact PDF filename and 1-based page."""

    filename: str
    page_number: int
    snippet: str
    rerank_score: float | None = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "filename": self.filename,
            "page_number": self.page_number,
            "snippet": self.snippet,
            "rerank_score": self.rerank_score,
        }


def is_refusal_response(answer: str) -> bool:
    """Check whether an answer matches or contains the canonical refusal message."""
    if not answer or not answer.strip():
        return True
    normalized = answer.strip()
    return REFUSAL_MESSAGE.lower() in normalized.lower()


def validate_and_finalize_citations(
    raw_answer: str,
    retrieved_chunks: List[RetrievedChunk],
) -> Tuple[str, List[CitationRecord]]:
    """Verify inline citations against retrieved chunks and prevent fabricated sources.

    - If the answer is a refusal or no chunks were provided, returns exact REFUSAL_MESSAGE.
    - Strips any fabricated [Source: X, Page Y] tag whose (filename, page) pair was NOT
      actually present in `retrieved_chunks`.
    - Appends verified source citations if the LLM produced a grounded answer without
      explicit inline tags.
    """
    if not retrieved_chunks or is_refusal_response(raw_answer):
        return REFUSAL_MESSAGE, []

    valid_sources: Dict[Tuple[str, int], RetrievedChunk] = {}
    for ch in retrieved_chunks:
        key = (ch.filename.strip(), int(ch.page_number))
        if key not in valid_sources:
            valid_sources[key] = ch

    verified_keys_in_order: List[Tuple[str, int]] = []
    seen_keys: Set[Tuple[str, int]] = set()

    def _replace_tag(match: re.Match) -> str:
        cited_file = match.group(1).strip()
        cited_page = int(match.group(2))
        key = (cited_file, cited_page)
        if key in valid_sources:
            if key not in seen_keys:
                seen_keys.add(key)
                verified_keys_in_order.append(key)
            return f"[Source: {cited_file}, Page {cited_page}]"
        return ""

    cleaned_answer = CITATION_REGEX.sub(_replace_tag, raw_answer).strip()
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer)

    if not cleaned_answer or is_refusal_response(cleaned_answer):
        return REFUSAL_MESSAGE, []

    if not verified_keys_in_order:
        for ch in retrieved_chunks[:2]:
            key = (ch.filename.strip(), int(ch.page_number))
            if key not in seen_keys:
                seen_keys.add(key)
                verified_keys_in_order.append(key)
        source_badges = " ".join(
            f"[Source: {fn}, Page {pg}]" for fn, pg in verified_keys_in_order
        )
        cleaned_answer = f"{cleaned_answer}\n\nSources: {source_badges}"

    records: List[CitationRecord] = []
    for key in verified_keys_in_order:
        ch = valid_sources[key]
        snippet = ch.text[:240].replace("\n", " ").strip()
        if len(ch.text) > 240:
            snippet += "..."
        records.append(
            CitationRecord(
                filename=ch.filename,
                page_number=ch.page_number,
                snippet=snippet,
                rerank_score=ch.rerank_score,
            )
        )

    return cleaned_answer, records
