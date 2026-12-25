"""Interactive chat interface with streaming responses, citations, and context inspection."""

from __future__ import annotations

from dataclasses import asdict
from typing import Optional

import streamlit as st

from backend.citation_handler import is_refusal_response, validate_and_finalize_citations
from backend.llm_client import LLMClientError
from backend.memory import ConversationMemory
from backend.rag_pipeline import DocuChatPipeline
from frontend.components import (
    render_citations_panel,
    render_retrieved_context_viewer,
)


def render_chat_interface(
    pipeline: DocuChatPipeline,
    memory: ConversationMemory,
    filename_filter: Optional[str] = None,
) -> None:
    """Render the conversational Q&A panel with streaming, citations, and retrieved context."""
    stats = pipeline.get_index_stats()

    if stats["total_chunks"] == 0:
        st.info(
            "👋 Welcome to **DocuChat Pro**. Upload one or more PDF files in the left sidebar "
            "and click **Process & Index PDFs** to start asking grounded questions."
        )

    if filename_filter:
        st.caption(f"🎯 **Active Document Filter:** `{filename_filter}`")

    # Render existing conversation history
    for turn in memory.turns:
        with st.chat_message(turn.role):
            if turn.role == "user":
                st.markdown(turn.content)
                if turn.standalone_query and turn.standalone_query != turn.content:
                    st.caption(f"🔄 Rewritten standalone query: *{turn.standalone_query}*")
            else:
                if turn.is_refusal:
                    st.warning(turn.content)
                else:
                    st.markdown(turn.content)
                if turn.citations:
                    render_citations_panel(turn.citations)
                if turn.retrieved_chunks:
                    render_retrieved_context_viewer(turn.retrieved_chunks, expanded=False)

    prompt = st.chat_input(
        "Ask a question strictly grounded in your uploaded PDF documents...",
        disabled=stats["total_chunks"] == 0,
    )

    if not prompt:
        return

    # Display user turn immediately
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Rewriting query, running Hybrid Search (BM25 + BGE), and reranking..."):
                standalone_query, qualified_chunks, token_stream = pipeline.stream_answer_question(
                    question=prompt,
                    memory=memory,
                    filename_filter=filename_filter,
                )

            if standalone_query and standalone_query != prompt.strip():
                st.caption(f"🔄 Rewritten standalone query: *{standalone_query}*")

            # Stream response tokens cleanly
            placeholder = st.empty()
            accumulated = ""
            for token in token_stream:
                accumulated += token
                placeholder.markdown(accumulated + "▌")

            # Post-process to enforce strict citation verification and refusal rules
            final_answer, verified_citations = validate_and_finalize_citations(
                raw_answer=accumulated,
                retrieved_chunks=qualified_chunks,
            )
            refusal_flag = is_refusal_response(final_answer)

            placeholder.empty()
            if refusal_flag:
                st.warning(final_answer)
            else:
                st.markdown(final_answer)

            citation_dicts = [c.to_dict() for c in verified_citations]
            chunk_dicts = [asdict(ch) for ch in qualified_chunks]

            if citation_dicts:
                render_citations_panel(citation_dicts)
            if chunk_dicts:
                render_retrieved_context_viewer(chunk_dicts, expanded=False)

            # Persist turn in conversation memory
            memory.add_user_message(content=prompt, standalone_query=standalone_query)
            memory.add_assistant_message(
                content=final_answer,
                citations=citation_dicts,
                retrieved_chunks=chunk_dicts,
                is_refusal=refusal_flag,
            )

        except LLMClientError as exc:
            st.error(f"LLM Error: {exc}")
        except Exception as exc:
            st.error(f"An unexpected error occurred while generating the answer: {exc}")
