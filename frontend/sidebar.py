"""Sidebar navigation, PDF upload widget, document list, and index management."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from backend.memory import ConversationMemory
from backend.rag_pipeline import DocuChatPipeline


def render_sidebar(
    pipeline: DocuChatPipeline,
    memory: ConversationMemory,
) -> tuple[str, Optional[str]]:
    """Render the left sidebar and return (selected_page, optional_filename_filter)."""
    with st.sidebar:
        st.markdown("## 📚 DocuChat Pro")
        st.caption("Grounded Hybrid-RAG PDF Assistant")
        st.divider()

        page = st.radio(
            "Navigation",
            options=["Dashboard & Chat", "Document Manager", "Settings"],
            index=0,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### 📤 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key="sidebar_pdf_uploader",
            help=f"Max {pipeline.settings.max_file_size_mb} MB per file.",
        )

        if uploaded_files:
            if len(uploaded_files) > pipeline.settings.max_files_per_upload:
                st.error(
                    f"Too many files selected ({len(uploaded_files)}). "
                    f"Max allowed per batch is {pipeline.settings.max_files_per_upload}."
                )
            elif st.button("Process & Index PDFs", type="primary", use_container_width=True):
                progress = st.progress(0, text="Starting PDF ingestion...")
                reports = []
                total = len(uploaded_files)
                for idx, uf in enumerate(uploaded_files, start=1):
                    progress.progress(
                        int(((idx - 1) / total) * 100),
                        text=f"Processing {uf.name} ({idx}/{total})...",
                    )
                    report = pipeline.ingest_pdf(
                        filename=uf.name,
                        file_bytes=uf.getvalue(),
                    )
                    reports.append(report)
                progress.progress(100, text="Processing complete.")
                st.session_state["last_ingestion_reports"] = reports
                st.rerun()

        # Display latest ingestion status feedback
        if "last_ingestion_reports" in st.session_state and st.session_state["last_ingestion_reports"]:
            with st.expander("Last Upload Status", expanded=True):
                for rep in st.session_state["last_ingestion_reports"]:
                    if rep.status == "indexed":
                        st.success(rep.message)
                    elif rep.status == "duplicate":
                        st.info(rep.message)
                    elif rep.status == "warning":
                        st.warning(rep.message)
                    else:
                        st.error(rep.message)

        st.divider()
        stats = pipeline.get_index_stats()
        docs = stats["documents"]

        st.markdown(f"### 🗂️ Indexed Documents ({len(docs)})")
        filename_filter: Optional[str] = None
        if docs:
            doc_options = ["All Indexed PDFs"] + [d["filename"] for d in docs]
            selected_scope = st.selectbox(
                "Search Scope",
                options=doc_options,
                index=0,
                help="Restrict retrieval to a specific PDF or search across all uploaded PDFs.",
            )
            if selected_scope != "All Indexed PDFs":
                filename_filter = selected_scope

            for d in docs:
                st.caption(
                    f"• **{d['filename']}** ({d['indexed_pages']} pages, {d['chunk_count']} chunks)"
                )
        else:
            st.caption("No PDFs indexed yet. Upload documents above to begin.")

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Clear Chat", use_container_width=True):
                memory.clear()
                st.rerun()
        with col_b:
            if st.button("Clear Index", use_container_width=True):
                pipeline.clear_all_documents()
                memory.clear()
                st.session_state.pop("last_ingestion_reports", None)
                st.rerun()

    return page, filename_filter
