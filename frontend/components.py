"""Reusable UI styling, metric cards, citation badges, and context viewers."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st


CUSTOM_CSS = """
<style>
    /* Global SaaS Dashboard Typography & Spacing */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Hero Header Card */
    .docuchat-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        padding: 1.4rem 1.75rem;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 1.25rem;
    }
    .docuchat-hero h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .docuchat-hero p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #cbd5e1;
    }

    /* Metric KPI Cards */
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.25rem;
    }

    /* Citation Pills */
    .citation-badge {
        display: inline-block;
        background-color: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        border-radius: 6px;
        padding: 0.2rem 0.55rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem 0.35rem 0.2rem 0;
    }

    /* Retrieved Chunk Card */
    .chunk-box {
        background-color: #f8fafc;
        border-left: 3px solid #2563eb;
        border-top: 1px solid #e2e8f0;
        border-right: 1px solid #e2e8f0;
        border-bottom: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.6rem;
        font-size: 0.88rem;
        color: #1e293b;
    }
    .chunk-meta {
        font-size: 0.78rem;
        font-weight: 600;
        color: #334155;
        margin-bottom: 0.35rem;
    }
</style>
"""


def inject_custom_css() -> None:
    """Inject SaaS dashboard styles into the Streamlit app."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_header(title: str, subtitle: str) -> None:
    """Render a consistent top banner."""
    st.markdown(
        f"""
        <div class="docuchat-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(stats: Dict[str, Any], llm_ready: bool, model_name: str) -> None:
    """Display top-level workspace metrics."""
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Indexed PDFs</div>
                <div class="kpi-value">{stats.get("document_count", 0)}</div>
                <div class="kpi-sub">Deduplicated via SHA-256</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Extracted Pages</div>
                <div class="kpi-value">{stats.get("total_pages", 0)}</div>
                <div class="kpi-sub">1-based page metadata</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Vector + BM25 Chunks</div>
                <div class="kpi-value">{stats.get("total_chunks", 0)}</div>
                <div class="kpi-sub">Hybrid RRF + Reranker</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        status_text = "Connected" if llm_ready else "Key Missing"
        status_color = "#15803d" if llm_ready else "#b91c1c"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">LLM Status</div>
                <div class="kpi-value" style="color:{status_color}; font-size:1.25rem;">{status_text}</div>
                <div class="kpi-sub">{model_name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_citations_panel(citations: List[Dict[str, Any]]) -> None:
    """Render verified source PDF badges and snippets."""
    if not citations:
        return

    badges_html = "".join(
        f'<span class="citation-badge">📄 {c["filename"]} — Page {c["page_number"]}</span>'
        for c in citations
    )
    st.markdown(f"**Verified Sources:**<br>{badges_html}", unsafe_allow_html=True)


def render_retrieved_context_viewer(chunks: List[Dict[str, Any]], expanded: bool = False) -> None:
    """Render an expandable viewer showing reranked chunks and retrieval scores."""
    if not chunks:
        return

    with st.expander(f"🔍 View Retrieved & Reranked Context ({len(chunks)} passages)", expanded=expanded):
        for idx, ch in enumerate(chunks, start=1):
            rerank_val = ch.get("rerank_score")
            rrf_val = ch.get("rrf_score")
            sem_val = ch.get("semantic_score")
            bm25_val = ch.get("bm25_score")

            score_parts = []
            if rerank_val is not None:
                score_parts.append(f"CrossEncoder Logit: {rerank_val:.4f}")
            if rrf_val is not None:
                score_parts.append(f"RRF: {rrf_val:.4f}")
            if sem_val is not None:
                score_parts.append(f"Cosine: {sem_val:.4f}")
            if bm25_val is not None:
                score_parts.append(f"BM25: {bm25_val:.4f}")

            scores_str = " | ".join(score_parts)
            escaped_text = (
                str(ch.get("text", ""))
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace("\n", "<br>")
            )

            st.markdown(
                f"""
                <div class="chunk-box">
                    <div class="chunk-meta">
                        #{idx} • {ch.get("filename", "unknown.pdf")} (Page {ch.get("page_number", "?")})
                        <br><span style="color:#64748b; font-weight:500;">{scores_str}</span>
                    </div>
                    <div>{escaped_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
