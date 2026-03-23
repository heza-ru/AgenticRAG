"""
Step 3 — Agentic RAG Chatbot powered by LangGraph.

This implements a Corrective RAG (CRAG) pattern, which is the key difference
between naive RAG and Agentic RAG:

  Naive RAG:    question → retrieve → generate
  Agentic RAG:  question → retrieve → grade relevance
                              ↑              ↓
                         retrieve ← rewrite query  (if docs not relevant)
                                         ↓
                                      generate

The agent decides autonomously whether retrieved documents are good enough,
and can reformulate the query up to MAX_RETRIES times before giving up and
generating anyway.  This self-correction loop is what makes it "agentic".
"""

import os
import uuid
from typing import Annotated, Literal, Sequence, TypedDict

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

# ── Page config (must be first Streamlit call) ─────────────────────────────────

st.set_page_config(
    page_title="Agentic RAG",
    page_icon="assets/favicon.svg" if os.path.exists("assets/favicon.svg") else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* ── Global font & background ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Hide default Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Sidebar styling ── */
    [data-testid="stSidebar"] {
        background: #0f1117;
        border-right: 1px solid #1e2130;
    }
    [data-testid="stSidebar"] * {
        color: #c9d1d9 !important;
    }

    /* ── Main content area ── */
    .main .block-container {
        padding-top: 2rem;
        max-width: 860px;
    }

    /* ── Chat message bubbles ── */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 0.25rem 0.5rem;
        margin-bottom: 0.5rem;
    }

    /* ── Input bar ── */
    [data-testid="stChatInput"] textarea {
        border-radius: 10px;
        font-size: 0.95rem;
    }

    /* ── Status / step tracker ── */
    [data-testid="stStatus"] {
        border-radius: 8px;
        font-size: 0.85rem;
    }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }

    /* ── Header badge ── */
    .header-badge {
        display: inline-block;
        background: #1c2a3a;
        border: 1px solid #1f6feb;
        color: #58a6ff;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.75rem;
        font-weight: 500;
        letter-spacing: 0.04em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── LLM & vector store setup ──────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading models…")
def load_resources():
    emb = OllamaEmbeddings(model=os.getenv("EMBEDDING_MODEL"))
    vs = Chroma(
        collection_name=os.getenv("COLLECTION_NAME"),
        embedding_function=emb,
        persist_directory=os.getenv("DATABASE_LOCATION"),
    )
    model = init_chat_model(
        os.getenv("CHAT_MODEL"),
        model_provider=os.getenv("MODEL_PROVIDER"),
        temperature=0,
    )
    return emb, vs, model


embeddings, vector_store, llm = load_resources()

# ── Graph state ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    documents: list[Document]
    retries: int


MAX_RETRIES = 2

# ── Chains ────────────────────────────────────────────────────────────────────

_grade_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a relevance grader. Given a user question and a retrieved document, "
        "decide whether the document contains information useful for answering the question. "
        "Reply with only 'yes' or 'no'.",
    ),
    ("human", "Question: {question}\n\nDocument:\n{document}"),
])
_grader = _grade_prompt | llm | StrOutputParser()

_rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a search-query optimizer. Rewrite the given question so it will "
        "return better results from a semantic vector search. "
        "Return only the improved question — no explanation.",
    ),
    ("human", "Original question: {question}"),
])
_rewriter = _rewrite_prompt | llm | StrOutputParser()

_generate_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a knowledgeable assistant. Answer the user's question using only "
        "the provided context. Cite the source URL for every claim you make. "
        "If the context is insufficient, say so honestly.\n\n"
        "Context:\n{context}",
    ),
    ("placeholder", "{messages}"),
])
_generator = _generate_prompt | llm | StrOutputParser()

# ── Graph nodes ───────────────────────────────────────────────────────────────

def retrieve_node(state: AgentState) -> dict:
    question = state["messages"][-1].content
    docs = vector_store.similarity_search(question, k=4)
    return {"documents": docs}


def grade_documents_node(state: AgentState) -> dict:
    question = state["messages"][-1].content
    relevant: list[Document] = []
    for doc in state["documents"]:
        verdict = _grader.invoke({"question": question, "document": doc.page_content})
        if verdict.strip().lower().startswith("yes"):
            relevant.append(doc)
    return {"documents": relevant}


def rewrite_query_node(state: AgentState) -> dict:
    original = state["messages"][-1].content
    better = _rewriter.invoke({"question": original})
    return {
        "messages": [HumanMessage(content=better)],
        "retries": state.get("retries", 0) + 1,
    }


def generate_node(state: AgentState) -> dict:
    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
        for doc in state["documents"]
    )
    answer = _generator.invoke({"context": context, "messages": state["messages"]})
    return {"messages": [AIMessage(content=answer)]}


# ── Routing ───────────────────────────────────────────────────────────────────

def route_after_grading(state: AgentState) -> Literal["generate", "rewrite_query"]:
    if state["documents"] or state.get("retries", 0) >= MAX_RETRIES:
        return "generate"
    return "rewrite_query"


# ── Build graph ───────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def build_agent():
    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade_documents", grade_documents_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("generate", generate_node)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges("grade_documents", route_after_grading)
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate", END)
    return builder.compile(checkpointer=MemorySaver())


agent = build_agent()

# ── Session state ─────────────────────────────────────────────────────────────

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "display_messages" not in st.session_state:
    st.session_state.display_messages = []
if "step_history" not in st.session_state:
    st.session_state.step_history = []
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0
if "total_rewrites" not in st.session_state:
    st.session_state.total_rewrites = 0

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Agentic RAG")
    st.markdown(
        '<span class="header-badge">Corrective RAG · LangGraph</span>',
        unsafe_allow_html=True,
    )
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Queries", st.session_state.total_queries)
    with col2:
        st.metric("Rewrites", st.session_state.total_rewrites)

    st.divider()

    st.markdown("**How it works**")
    st.markdown(
        """
        1. **Retrieve** — fetch top-4 chunks from ChromaDB
        2. **Grade** — LLM scores each doc for relevance
        3. **Rewrite** *(if needed)* — reformulate the query
        4. **Generate** — answer grounded in relevant docs
        """,
        unsafe_allow_html=False,
    )

    st.divider()

    st.markdown("**Models**")
    st.caption(f"Chat: `{os.getenv('CHAT_MODEL', 'not set')}`")
    st.caption(f"Embed: `{os.getenv('EMBEDDING_MODEL', 'not set')}`")
    st.caption(f"Provider: `{os.getenv('MODEL_PROVIDER', 'not set')}`")

    st.divider()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.display_messages = []
        st.session_state.step_history = []
        st.session_state.total_queries = 0
        st.session_state.total_rewrites = 0
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

# ── Main chat area ────────────────────────────────────────────────────────────

st.markdown("### Knowledge Assistant")
st.caption("Ask anything about the ingested Wikipedia articles.")

# Render existing messages
for msg in st.session_state.display_messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

user_question = st.chat_input("Ask a question…")

if user_question:
    with st.chat_message("user"):
        st.markdown(user_question)
    st.session_state.display_messages.append(HumanMessage(content=user_question))
    st.session_state.total_queries += 1

    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.chat_message("assistant"):
        steps_taken: list[str] = []

        with st.status("Processing…", expanded=True) as status:
            step_labels = {
                "retrieve": "Retrieving documents",
                "grade_documents": "Grading relevance",
                "rewrite_query": "Rewriting query",
                "generate": "Generating answer",
            }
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
                    label = step_labels.get(node_name, node_name)
                    st.write(f"**{label}**")
                    if node_name == "rewrite_query":
                        st.session_state.total_rewrites += 1

            status.update(
                label=f"Done — {len(steps_taken)} step(s)",
                state="complete",
                expanded=False,
            )

        st.session_state.step_history.append(steps_taken)

        graph_snapshot = agent.get_state(config)
        ai_response = next(
            (
                m.content
                for m in reversed(graph_snapshot.values["messages"])
                if isinstance(m, AIMessage)
            ),
            "No response generated.",
        )

        st.markdown(ai_response)
        st.session_state.display_messages.append(AIMessage(content=ai_response))
