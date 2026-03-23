"""
Agentic RAG — Multi-page Streamlit app entry point.
Run with: streamlit run app.py
"""

import streamlit as st
from rag_core import apply_styles

st.set_page_config(
    page_title="Agentic RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Agentic RAG")
    st.markdown(
        '<span class="badge badge-blue">Experiment</span>'
        '<span class="badge badge-green">LangGraph</span>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption("Navigate using the pages above or the cards below.")

# ── Hero ──────────────────────────────────────────────────────────────────────

st.markdown("# RAG Systems — Experiment")
st.markdown(
    "A practical exploration of retrieval-augmented generation: "
    "from a naive linear pipeline to a self-correcting agentic loop. "
    "Each page isolates one design so nuances and trade-offs are visible."
)
st.divider()

# ── Feature cards ─────────────────────────────────────────────────────────────

col1, col2, col3 = st.columns(3, gap="large")

with col1:
    st.markdown(
        """
        <div class="feature-card">
          <span class="badge badge-gray">Page 1</span>
          <h3>Simple RAG</h3>
          <p>
            Classic retrieve-then-generate pipeline. The model answers
            regardless of whether the retrieved documents are relevant.
            Fast, predictable, but prone to hallucination on poor queries.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_Simple_RAG.py", label="Open Simple RAG →", use_container_width=True)

with col2:
    st.markdown(
        """
        <div class="feature-card">
          <span class="badge badge-blue">Page 2</span>
          <h3>Agentic RAG</h3>
          <p>
            LangGraph-powered corrective loop. Grades each document for
            relevance, rewrites the query when needed, and retries —
            up to a configurable limit — before generating.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Agentic_RAG.py", label="Open Agentic RAG →", use_container_width=True)

with col3:
    st.markdown(
        """
        <div class="feature-card">
          <span class="badge badge-orange">Page 3</span>
          <h3>Compare</h3>
          <p>
            Send the same query through both pipelines simultaneously.
            Inspect responses side by side, compare latency and relevancy
            metrics, and request an AI-generated verdict.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/3_Compare.py", label="Open Compare →", use_container_width=True)

# ── Architecture overview ─────────────────────────────────────────────────────

st.divider()
st.markdown("### How the pipelines differ")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("**Simple RAG** — fixed linear flow")
    st.code(
        "question\n  → embed query\n  → similarity search (k=4)\n  → generate answer",
        language="text",
    )
with c2:
    st.markdown("**Agentic RAG** — self-correcting loop")
    st.code(
        "question\n  → retrieve (k=4)\n  → grade each doc (LLM)\n"
        "  → if no relevant docs: rewrite query → retrieve again\n"
        "  → generate from graded context",
        language="text",
    )
