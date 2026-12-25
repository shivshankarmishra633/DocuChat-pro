"""Conversational memory buffer for multi-turn follow-up resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List


@dataclass
class ChatTurn:
    """Represents a single user or assistant turn in conversation history."""

    role: str  # "user" or "assistant"
    content: str
    standalone_query: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)
    is_refusal: bool = False
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )


class ConversationMemory:
    """Maintains bounded multi-turn dialogue history.

    Note: History is used ONLY to rewrite ambiguous follow-up questions into standalone
    retrieval queries. It is NEVER injected as factual evidence into the final answer prompt.
    """

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max(1, max_turns)
        self.turns: List[ChatTurn] = []

    def add_user_message(self, content: str, standalone_query: str = "") -> None:
        self.turns.append(
            ChatTurn(
                role="user",
                content=content.strip(),
                standalone_query=standalone_query.strip() or content.strip(),
            )
        )
        self._trim()

    def add_assistant_message(
        self,
        content: str,
        citations: List[Dict[str, Any]] | None = None,
        retrieved_chunks: List[Dict[str, Any]] | None = None,
        is_refusal: bool = False,
    ) -> None:
        self.turns.append(
            ChatTurn(
                role="assistant",
                content=content.strip(),
                citations=citations or [],
                retrieved_chunks=retrieved_chunks or [],
                is_refusal=is_refusal,
            )
        )
        self._trim()

    def _trim(self) -> None:
        max_messages = self.max_turns * 2
        if len(self.turns) > max_messages:
            self.turns = self.turns[-max_messages:]

    def get_recent_dialogue(self, max_pairs: int = 4) -> List[Dict[str, str]]:
        """Return recent user/assistant exchanges formatted for the query rewriter."""
        if not self.turns:
            return []
        slice_turns = self.turns[-(max_pairs * 2) :]
        return [{"role": t.role, "content": t.content} for t in slice_turns]

    def clear(self) -> None:
        """Reset all conversation history."""
        self.turns = []
