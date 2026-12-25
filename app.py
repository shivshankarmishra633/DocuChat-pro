"""DocuChat Pro — Main Streamlit Application Entrypoint."""

from __future__ import annotations

import streamlit as st

from backend.config import Settings, get_settings
from backend.memory import ConversationMemory
from backend.rag_pipeline import DocuChatPipeline
from frontend.chat_interface import render_chat_interface
from frontend.components import inject_custom_css, render_header, render_kpi_row
from frontend.sidebar import render_sidebar

st.set_page_config(
    page_title="DocuChat Pro | Grounded PDF RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    if "settings" not in st.session_state:
        st.session_state["settings"] = get_settings()
    if "pipeline" not in st.session_state:
        st.session_state["pipeline"] = DocuChatPipeline(settings=st.session_state["settings"])
    if "memory" not in st.session_state:
        st.session_state["memory"] = ConversationMemory(
            max_turns=st.session_state["settings"].max_history_turns
        )


def _render_document_manager(pipeline: DocuChatPipeline, memory: ConversationMemory) -> None:
    render_header(
        "Document Manager",
        "Inspect indexed PDFs, chunk counts, page coverage, or remove individual files from the vector & BM25 indexes.",
    )
    stats = pipeline.get_index_stats()
    docs = stats["documents"]

    if not docs:
        st.info("No PDF documents are currently indexed. Use the sidebar uploader to add PDFs.")
        return

    for doc in docs:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([4, 2, 2, 1.5])
            c1.markdown(f"**📄 {doc['filename']}**")
            c1.caption(f"SHA-256: `{doc['doc_hash'][:16]}...`")
            c2.metric("Indexed Pages", doc["indexed_pages"])
            c3.metric("Chunks", doc["chunk_count"])
            with c4:
                st.write("")
                if st.button("Delete", key=f"del_{doc['doc_hash']}", use_container_width=True):
                    pipeline.delete_document(doc["doc_hash"])
                    st.rerun()

    st.divider()
    if st.button("🗑️ Clear Entire Document Index", type="secondary"):
        pipeline.clear_all_documents()
        memory.clear()
        st.success("All documents, embeddings, and BM25 entries have been cleared.")
        st.rerun()


def _render_settings_page(pipeline: DocuChatPipeline, memory: ConversationMemory) -> None:
    render_header(
        "Pipeline & Model Settings",
        "Configure your OpenAI-compatible LLM endpoint, retrieval top-k thresholds, and chunking parameters.",
    )
    current: Settings = st.session_state["settings"]

    with st.form("settings_form"):
        st.subheader("1. Gemini LLM Configuration")
        col1, col2 = st.columns(2)
        with col1:
            api_key = st.text_input(
                "GEMINI_API_KEY",
                value=current.gemini_api_key,
                type="password",
                help="Stored only in current session memory unless configured in `.env`.",
            )
            base_url = st.text_input(
                "GEMINI_BASE_URL",
                value=current.gemini_base_url,
                help="Default: https://generativelanguage.googleapis.com/v1beta/openai/",
            )
        with col2:
            llm_model = st.text_input("LLM Model Name", value=current.llm_model)
            temperature = st.slider(
                "LLM Temperature",
                min_value=0.0,
                max_value=1.0,
                value=float(current.llm_temperature),
                step=0.05,
            )

        st.subheader("2. Hybrid Retrieval & Cross-Encoder Reranking")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            semantic_top_k = st.number_input(
                "Semantic Top-K", min_value=1, max_value=50, value=int(current.semantic_top_k)
            )
        with r2:
            bm25_top_k = st.number_input(
                "BM25 Top-K", min_value=1, max_value=50, value=int(current.bm25_top_k)
            )
        with r3:
            rerank_top_k = st.number_input(
                "Rerank Top-K", min_value=1, max_value=20, value=int(current.rerank_top_k)
            )
        with r4:
            min_rerank_score = st.number_input(
                "Min Rerank Logit",
                min_value=-15.0,
                max_value=15.0,
                value=float(current.min_rerank_score),
                step=0.5,
                help="Cross-encoder raw logits are unbounded (not probabilities). Chunks below this threshold are rejected.",
            )

        st.subheader("3. Token Chunking Parameters (Applies to Newly Uploaded PDFs)")
        ch1, ch2 = st.columns(2)
        with ch1:
            chunk_size_tokens = st.number_input(
                "Chunk Size (Tokens)",
                min_value=100,
                max_value=2000,
                value=int(current.chunk_size_tokens),
                step=50,
            )
        with ch2:
            chunk_overlap_tokens = st.number_input(
                "Chunk Overlap (Tokens)",
                min_value=0,
                max_value=500,
                value=int(current.chunk_overlap_tokens),
                step=15,
            )

        submitted = st.form_submit_button("Save Settings", type="primary")
        if submitted:
            if chunk_overlap_tokens >= chunk_size_tokens:
                st.error("Chunk overlap must be strictly less than chunk size.")
            else:
                updated = Settings(
                    
                    gemini_api_key=api_key,
                    gemini_base_url=base_url,
                    llm_model=llm_model,
                    llm_temperature=float(temperature),
                    llm_max_tokens=current.llm_max_tokens,
                    embedding_model=current.embedding_model,
                    reranker_model=current.reranker_model,
                    embedding_batch_size=current.embedding_batch_size,
                    chunk_size_tokens=int(chunk_size_tokens),
                    chunk_overlap_tokens=int(chunk_overlap_tokens),
                    semantic_top_k=int(semantic_top_k),
                    bm25_top_k=int(bm25_top_k),
                    rrf_k=current.rrf_k,
                    rerank_top_k=int(rerank_top_k),
                    min_rerank_score=float(min_rerank_score),
                    upload_dir=current.upload_dir,
                    chroma_persist_dir=current.chroma_persist_dir,
                    chroma_collection_name=current.chroma_collection_name,
                    max_file_size_mb=current.max_file_size_mb,
                    max_files_per_upload=current.max_files_per_upload,
                    max_history_turns=current.max_history_turns,
                
                )
                st.session_state["settings"] = updated
                pipeline.update_settings(updated)
                memory.max_turns = updated.max_history_turns
                st.success("Runtime settings updated.")


def main() -> None:
    inject_custom_css()
    _init_state()

    pipeline: DocuChatPipeline = st.session_state["pipeline"]
    memory: ConversationMemory = st.session_state["memory"]
    settings: Settings = st.session_state["settings"]

    page, filename_filter = render_sidebar(pipeline=pipeline, memory=memory)

    if page == "Dashboard & Chat":
        render_header(
            "DocuChat Pro — Grounded Enterprise PDF Assistant",
            "Hybrid Retrieval (BGE-Small Cosine + BM25 RRF) • Cross-Encoder Reranking • Strict Page-Level Citations",
        )
        stats = pipeline.get_index_stats()
        render_kpi_row(
            stats=stats,
            llm_ready=settings.is_llm_configured,
            model_name=settings.llm_model,
        )
        st.write("")
        render_chat_interface(
            pipeline=pipeline,
            memory=memory,
            filename_filter=filename_filter,
        )
    elif page == "Document Manager":
        _render_document_manager(pipeline=pipeline, memory=memory)
    elif page == "Settings":
        _render_settings_page(pipeline=pipeline, memory=memory)


if __name__ == "__main__":
    main()
