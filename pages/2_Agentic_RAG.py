"""
Page 2 — Agentic RAG chatbot.

LangGraph Corrective RAG (CRAG): retrieve → grade → [rewrite →] generate.
The agent self-corrects by grading document relevance and rewriting the
query when retrieved docs are not useful.
"""

import os
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from rag_core import MAX_RETRIES, AgentState, apply_styles, build_agent, get_resources

st.set_page_config(
    page_title="Agentic RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()

get_resources()
agent = build_agent()

# ── Session state ─────────────────────────────────────────────────────────────

if "agent_thread_id" not in st.session_state:
    st.session_state.agent_thread_id = str(uuid.uuid4())
if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []
if "agent_queries" not in st.session_state:
    st.session_state.agent_queries = 0
if "agent_rewrites" not in st.session_state:
    st.session_state.agent_rewrites = 0
if "agent_avg_time" not in st.session_state:
    st.session_state.agent_avg_time = 0.0

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Agentic RAG")
    st.markdown(
        '<span class="badge badge-blue">CRAG</span>'
        '<span class="badge badge-green">LangGraph</span>',
        unsafe_allow_html=True,
    )
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Queries", st.session_state.agent_queries)
    with col2:
        st.metric("Rewrites", st.session_state.agent_rewrites)
    with col3:
        avg = st.session_state.agent_avg_time
        st.metric("Avg time", f"{avg:.1f}s")

    st.divider()

    st.markdown("**Agent graph**")
    st.code(
        "START\n→ retrieve\n→ grade_documents\n"
        "  ├─ generate (relevant)\n"
        "  └─ rewrite_query\n"
        "       └─ retrieve (loop)\n→ END",
        language="text",
    )
    st.caption(f"Max retries: {MAX_RETRIES}")

    st.divider()

    st.markdown("**Models**")
    st.caption(f"Chat: `{os.getenv('CHAT_MODEL', 'not set')}`")
    st.caption(f"Embed: `{os.getenv('EMBEDDING_MODEL', 'not set')}`")

    st.divider()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.agent_messages = []
        st.session_state.agent_queries = 0
        st.session_state.agent_rewrites = 0
        st.session_state.agent_avg_time = 0.0
        st.session_state.agent_thread_id = str(uuid.uuid4())
        st.rerun()

# ── Step label mapping ────────────────────────────────────────────────────────

_STEP_LABELS = {
    "retrieve": "Retrieving documents",
    "grade_documents": "Grading relevance",
    "rewrite_query": "Rewriting query",
    "generate": "Generating answer",
}

# ── Main ──────────────────────────────────────────────────────────────────────

st.markdown("### Agentic RAG — Chat")
st.caption("Corrective RAG loop: grades document relevance and rewrites queries when needed.")

for entry in st.session_state.agent_messages:
    msg, steps = entry["msg"], entry.get("steps", [])
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)
        if role == "assistant" and steps:
            step_str = " → ".join(_STEP_LABELS.get(s, s) for s in steps)
            st.caption(f"Steps: {step_str}")

user_question = st.chat_input("Ask something…")

if user_question:
    with st.chat_message("user"):
        st.markdown(user_question)
    st.session_state.agent_messages.append({"msg": HumanMessage(content=user_question)})

    config = {"configurable": {"thread_id": st.session_state.agent_thread_id}}
    steps_taken: list[str] = []
    turn_rewrites = 0

    import time
    t0 = time.perf_counter()

    with st.chat_message("assistant"):
        with st.status("Processing…", expanded=True) as status:
            for event in agent.stream(
                {
                    "messages": [HumanMessage(content=user_question)],
                    "documents": [],
                    "retries": 0,
                },
                config=config,
                stream_mode="updates",
            ):
                for node_name in event:
                    steps_taken.append(node_name)
                    label = _STEP_LABELS.get(node_name, node_name)
                    st.write(f"**{label}**")
                    if node_name == "rewrite_query":
                        turn_rewrites += 1

            elapsed = time.perf_counter() - t0
            status.update(
                label=f"Done — {len(steps_taken)} step(s) · {elapsed:.2f}s",
                state="complete",
                expanded=False,
            )

        snapshot = agent.get_state(config)
        ai_response = next(
            (
                m.content
                for m in reversed(snapshot.values["messages"])
                if isinstance(m, AIMessage)
            ),
            "No response generated.",
        )

        st.markdown(ai_response)
        step_str = " → ".join(_STEP_LABELS.get(s, s) for s in steps_taken)
        st.caption(f"Steps: {step_str}")

    st.session_state.agent_messages.append({
        "msg": AIMessage(content=ai_response),
        "steps": steps_taken,
    })

    n = st.session_state.agent_queries
    prev_avg = st.session_state.agent_avg_time
    st.session_state.agent_queries = n + 1
    st.session_state.agent_rewrites += turn_rewrites
    st.session_state.agent_avg_time = (prev_avg * n + elapsed) / (n + 1)
