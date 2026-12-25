"""Follow-up question rewriting into standalone search queries."""

from __future__ import annotations

from typing import Dict, List, Optional

from backend.llm_client import LLMClientError, OpenAICompatibleClient
from backend.prompt_templates import QUERY_REWRITE_SYSTEM_PROMPT


class QueryRewriter:
    """Rewrites context-dependent follow-up queries into standalone retrieval queries."""

    def __init__(self, llm_client: Optional[OpenAICompatibleClient] = None) -> None:
        self.llm_client = llm_client

    def rewrite(
        self,
        question: str,
        chat_history: List[Dict[str, str]],
    ) -> str:
        """Rewrite `question` using `chat_history` if prior context exists.

        Falls back gracefully to the original question if there is no prior history
        or if the LLM call is unavailable.
        """
        cleaned = question.strip()
        if not cleaned:
            return ""

        if not chat_history or self.llm_client is None:
            return cleaned

        history_lines: List[str] = []
        for msg in chat_history[-6:]:
            role_label = "User" if msg.get("role") == "user" else "Assistant"
            content_snippet = msg.get("content", "")[:400]
            history_lines.append(f"{role_label}: {content_snippet}")

        formatted_history = "\n".join(history_lines)
        messages = [
            {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Conversation History:\n{formatted_history}\n\n"
                    f"Follow-up Question: {cleaned}\n\n"
                    "Standalone Search Query:"
                ),
            },
        ]

        try:
            rewritten = self.llm_client.generate(
                messages=messages,
                temperature=0.0,
                max_tokens=128,
            )
            rewritten = rewritten.strip().strip('"').strip("'")
            return rewritten if rewritten else cleaned
        except LLMClientError:
            return cleaned
