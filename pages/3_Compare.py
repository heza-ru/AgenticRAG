"""
Page 3 — Side-by-side comparison.

Runs the same query through both Simple RAG and Agentic RAG, then displays
responses, performance metrics, and an optional AI-generated verdict.
"""

import os

import streamlit as st

from rag_core import apply_styles, get_resources, get_verdict, run_agentic_rag_oneshot, run_simple_rag

st.set_page_config(
    page_title="Compare RAG Pipelines",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()

get_resources()

# ── Session state ─────────────────────────────────────────────────────────────

if "compare_history" not in st.session_state:
    st.session_state.compare_history = []  # list of comparison result dicts

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Compare")
    st.markdown(
        '<span class="badge badge-orange">Side-by-side</span>',
        unsafe_allow_html=True,
    )
    st.divider()

    st.metric("Comparisons run", len(st.session_state.compare_history))

    st.divider()

    st.markdown("**What is compared**")
    st.markdown(
        """
        - Response quality
        - Latency (wall-clock)
        - Docs retrieved vs relevant
        - Query rewrites (Agentic only)
        - AI verdict on relevancy
        """,
        unsafe_allow_html=False,
    )

    st.divider()

    st.markdown("**Models**")
    st.caption(f"Chat: `{os.getenv('CHAT_MODEL', 'not set')}`")
    st.caption(f"Embed: `{os.getenv('EMBEDDING_MODEL', 'not set')}`")

    st.divider()

    if st.button("Clear history", use_container_width=True):
        st.session_state.compare_history = []
        st.rerun()

# ── Main ──────────────────────────────────────────────────────────────────────

st.markdown("### Pipeline Comparison")
st.caption(
    "The same query is sent through both pipelines. "
    "Compare responses, latency, and document utilisation side by side."
)

query = st.text_input(
    "Enter your query",
    placeholder="e.g. What is machine learning?",
    label_visibility="collapsed",
)

run_btn = st.button("Run comparison", type="primary", use_container_width=False)

if run_btn and query.strip():

    placeholder_simple = None
    placeholder_agentic = None

    col_s, col_a = st.columns(2, gap="large")

    with col_s:
        st.markdown(
            '<span class="badge badge-gray">Simple RAG</span>',
            unsafe_allow_html=True,
        )
        simple_status = st.status("Running Simple RAG…", expanded=True)

    with col_a:
        st.markdown(
            '<span class="badge badge-blue">Agentic RAG</span>',
            unsafe_allow_html=True,
        )
        agentic_status = st.status("Waiting…", expanded=False)

    # ── Run Simple RAG first ──────────────────────────────────────────────────
    with simple_status:
        st.write("**Retrieving documents**")
        st.write("**Generating answer**")
        simple_result = run_simple_rag(query)
        simple_status.update(
            label=f"Simple RAG done — {simple_result['elapsed']:.2f}s",
            state="complete",
            expanded=False,
        )

    # ── Run Agentic RAG ───────────────────────────────────────────────────────
    _STEP_LABELS = {
        "retrieve": "Retrieving documents",
        "grade_documents": "Grading relevance",
        "rewrite_query": "Rewriting query",
        "generate": "Generating answer",
    }

    agentic_status.update(label="Running Agentic RAG…", expanded=True)
    with agentic_status:
        agentic_result = run_agentic_rag_oneshot(query)
        for step in agentic_result["steps"]:
            st.write(f"**{_STEP_LABELS.get(step, step)}**")
        agentic_status.update(
            label=f"Agentic RAG done — {agentic_result['elapsed']:.2f}s",
            state="complete",
            expanded=False,
        )

    # ── Display responses ─────────────────────────────────────────────────────
    st.divider()
    res_col_s, res_col_a = st.columns(2, gap="large")

    with res_col_s:
        st.markdown(
            '<div class="pipeline-card">'
            '<h4>Simple RAG — Response</h4>'
            f'<div class="response">{simple_result["answer"]}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        if simple_result["docs"]:
            with st.expander(f"Sources ({simple_result['docs_count']} retrieved)", expanded=False):
                for i, doc in enumerate(simple_result["docs"], 1):
                    src = doc.metadata.get("source", "unknown")
                    title = doc.metadata.get("title", "")
                    st.markdown(f"**{i}. [{title or src}]({src})**")
                    st.caption(
                        doc.page_content[:250] + "…"
                        if len(doc.page_content) > 250
                        else doc.page_content
                    )
                    if i < len(simple_result["docs"]):
                        st.divider()

    with res_col_a:
        st.markdown(
            '<div class="pipeline-card">'
            '<h4>Agentic RAG — Response</h4>'
            f'<div class="response">{agentic_result["answer"]}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        steps_str = " → ".join(
            _STEP_LABELS.get(s, s) for s in agentic_result["steps"]
        )
        with st.expander("Agent trace", expanded=False):
            st.caption(f"Steps: {steps_str}")
            st.caption(f"Query rewrites: {agentic_result['rewrites']}")
            st.caption(f"Docs retrieved: {agentic_result['docs_retrieved']}")
            st.caption(f"Docs after grading: {agentic_result['docs_relevant']}")

    # ── Metrics table ─────────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### Metrics")

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Simple — time", f"{simple_result['elapsed']:.2f}s")
    with m2:
        st.metric("Agentic — time", f"{agentic_result['elapsed']:.2f}s")
    with m3:
        st.metric("Docs (simple)", simple_result["docs_count"])
    with m4:
        st.metric("Docs retrieved", agentic_result["docs_retrieved"])
    with m5:
        st.metric("Docs relevant", agentic_result["docs_relevant"])

    rew_col, len_s_col, len_a_col, _ = st.columns([1, 1, 1, 2])
    with rew_col:
        st.metric("Query rewrites", agentic_result["rewrites"])
    with len_s_col:
        st.metric("Response length (S)", len(simple_result["answer"].split()))
    with len_a_col:
        st.metric("Response length (A)", len(agentic_result["answer"].split()))

    # ── AI Verdict ────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### AI Verdict")
    st.caption("The LLM evaluates both responses for accuracy, completeness, and source quality.")

    if st.button("Get AI verdict", type="secondary"):
        with st.spinner("Evaluating…"):
            verdict = get_verdict(query, simple_result["answer"], agentic_result["answer"])
        st.info(verdict)

    # ── Save to history ───────────────────────────────────────────────────────
    st.session_state.compare_history.append({
        "query": query,
        "simple": simple_result,
        "agentic": agentic_result,
    })

elif run_btn and not query.strip():
    st.warning("Please enter a query before running the comparison.")

# ── Previous comparisons ──────────────────────────────────────────────────────

if st.session_state.compare_history:
    st.divider()
    st.markdown("#### Previous comparisons")

    for i, entry in enumerate(reversed(st.session_state.compare_history), 1):
        with st.expander(f"{i}. {entry['query']}", expanded=False):
            prev_s, prev_a = st.columns(2, gap="large")
            with prev_s:
                st.markdown("**Simple RAG**")
                st.markdown(entry["simple"]["answer"])
                st.caption(
                    f"{entry['simple']['elapsed']:.2f}s · "
                    f"{entry['simple']['docs_count']} docs"
                )
            with prev_a:
                st.markdown("**Agentic RAG**")
                st.markdown(entry["agentic"]["answer"])
                st.caption(
                    f"{entry['agentic']['elapsed']:.2f}s · "
                    f"{entry['agentic']['docs_relevant']}/{entry['agentic']['docs_retrieved']} docs relevant · "
                    f"{entry['agentic']['rewrites']} rewrite(s)"
                )
