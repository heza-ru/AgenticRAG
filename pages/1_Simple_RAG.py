"""
Page 1 — Simple RAG chatbot.

Naive retrieve-then-generate pipeline: no document grading, no query rewriting.
Every retrieved document is passed directly to the LLM as context.
"""

import os
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from rag_core import apply_styles, get_resources, run_simple_rag

st.set_page_config(
    page_title="Simple RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()

_, vector_store, _ = get_resources()

# ── Session state ─────────────────────────────────────────────────────────────

if "simple_messages" not in st.session_state:
    st.session_state.simple_messages = []
if "simple_queries" not in st.session_state:
    st.session_state.simple_queries = 0
if "simple_avg_time" not in st.session_state:
    st.session_state.simple_avg_time = 0.0

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Simple RAG")
    st.markdown(
        '<span class="badge badge-gray">Naive Pipeline</span>',
        unsafe_allow_html=True,
    )
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Queries", st.session_state.simple_queries)
    with col2:
        avg = st.session_state.simple_avg_time
        st.metric("Avg time", f"{avg:.1f}s")

    st.divider()

    st.markdown("**Pipeline**")
    st.code("question\n→ retrieve (k=4)\n→ generate", language="text")

    st.divider()

    st.markdown("**Models**")
    st.caption(f"Chat: `{os.getenv('CHAT_MODEL', 'not set')}`")
    st.caption(f"Embed: `{os.getenv('EMBEDDING_MODEL', 'not set')}`")

    st.divider()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.simple_messages = []
        st.session_state.simple_queries = 0
        st.session_state.simple_avg_time = 0.0
        st.rerun()

# ── Main ──────────────────────────────────────────────────────────────────────

st.markdown("### Simple RAG — Chat")
st.caption("Retrieve-then-generate. No document grading or query rewriting.")

for entry in st.session_state.simple_messages:
    msg, docs = entry["msg"], entry.get("docs", [])
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)
        if role == "assistant" and docs:
            with st.expander(f"Sources used ({len(docs)} documents)", expanded=False):
                for i, doc in enumerate(docs, 1):
                    src = doc.metadata.get("source", "unknown")
                    title = doc.metadata.get("title", "")
                    st.markdown(f"**{i}. [{title or src}]({src})**")
                    st.caption(doc.page_content[:300] + "…" if len(doc.page_content) > 300 else doc.page_content)
                    if i < len(docs):
                        st.divider()

user_question = st.chat_input("Ask something…")

if user_question:
    with st.chat_message("user"):
        st.markdown(user_question)
    st.session_state.simple_messages.append({"msg": HumanMessage(content=user_question)})

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating…"):
            result = run_simple_rag(user_question)

        st.markdown(result["answer"])

        if result["docs"]:
            with st.expander(f"Sources used ({result['docs_count']} documents)", expanded=False):
                for i, doc in enumerate(result["docs"], 1):
                    src = doc.metadata.get("source", "unknown")
                    title = doc.metadata.get("title", "")
                    st.markdown(f"**{i}. [{title or src}]({src})**")
                    st.caption(doc.page_content[:300] + "…" if len(doc.page_content) > 300 else doc.page_content)
                    if i < len(result["docs"]):
                        st.divider()

        st.caption(f"Retrieved {result['docs_count']} docs · {result['elapsed']:.2f}s")

    st.session_state.simple_messages.append({
        "msg": AIMessage(content=result["answer"]),
        "docs": result["docs"],
    })

    n = st.session_state.simple_queries
    prev_avg = st.session_state.simple_avg_time
    st.session_state.simple_queries = n + 1
    st.session_state.simple_avg_time = (prev_avg * n + result["elapsed"]) / (n + 1)
