"""
Shared RAG infrastructure imported by every Streamlit page.

Public API
----------
apply_styles()                     inject shared CSS into current page
get_resources()                    cached (embeddings, vector_store, llm)
build_agent()                      cached LangGraph CRAG agent w/ MemorySaver
run_simple_rag(question)           naive RAG one-shot → dict
run_agentic_rag_oneshot(question)  CRAG one-shot w/ metrics → dict
get_verdict(question, a, b)        LLM comparison of two answers → str
"""

import os
import time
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

MAX_RETRIES = 2

# ── Shared CSS ────────────────────────────────────────────────────────────────

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }

[data-testid="stSidebar"] {
    background: #0d1117;
    border-right: 1px solid #21262d;
}
[data-testid="stSidebar"] * { color: #c9d1d9 !important; }

.main .block-container { padding-top: 2rem; max-width: 960px; }

[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 0.25rem 0.5rem;
    margin-bottom: 0.5rem;
}
[data-testid="stChatInput"] textarea { border-radius: 10px; font-size: 0.95rem; }
[data-testid="stStatus"] { border-radius: 8px; font-size: 0.85rem; }
[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 0.75rem 1rem;
}

/* badges */
.badge {
    display: inline-block; border-radius: 20px;
    padding: 2px 12px; font-size: 0.75rem;
    font-weight: 500; letter-spacing: 0.04em; margin-right: 6px;
}
.badge-blue   { background:#1c2a3a; border:1px solid #1f6feb; color:#58a6ff; }
.badge-green  { background:#0d2a1a; border:1px solid #2ea043; color:#3fb950; }
.badge-orange { background:#2a1a0d; border:1px solid #d29922; color:#e3b341; }
.badge-gray   { background:#1c2128; border:1px solid #30363d; color:#8b949e; }

/* pipeline result cards used on compare page */
.pipeline-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
}
.pipeline-card h4 { margin: 0 0 0.75rem 0; color: #e6edf3; font-size: 1rem; }
.pipeline-card .response {
    color: #c9d1d9; font-size: 0.9rem;
    line-height: 1.65; white-space: pre-wrap;
}

/* home page feature cards */
.feature-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 14px;
    padding: 1.5rem;
    height: 100%;
    transition: border-color 0.2s;
}
.feature-card:hover { border-color: #58a6ff; }
.feature-card h3 { color: #e6edf3; margin: 0.5rem 0; }
.feature-card p  { color: #8b949e; font-size: 0.9rem; line-height: 1.6; margin: 0; }
</style>
"""


def apply_styles() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


# ── Resource loading ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading models…")
def get_resources():
    """Return (embeddings, vector_store, llm) — loaded once per process."""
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


# ── Graph state type ──────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    documents: list[Document]
    retries: int


# ── Prompt templates ──────────────────────────────────────────────────────────

_GRADE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a relevance grader. Given a user question and a retrieved document, "
        "decide whether the document contains information useful for answering the question. "
        "Reply with only 'yes' or 'no'.",
    ),
    ("human", "Question: {question}\n\nDocument:\n{document}"),
])

_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a search-query optimizer. Rewrite the given question so it will "
        "return better results from a semantic vector search. "
        "Return only the improved question — no explanation.",
    ),
    ("human", "Original question: {question}"),
])

_GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a knowledgeable assistant. Answer the user's question using only "
        "the provided context. Cite the source URL for every claim you make. "
        "If the context is insufficient, say so honestly.\n\nContext:\n{context}",
    ),
    ("placeholder", "{messages}"),
])

_SIMPLE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a knowledgeable assistant. Answer the question using the provided "
        "context. Cite the source URL for every fact. If insufficient, say so.\n\nContext:\n{context}",
    ),
    ("human", "{question}"),
])

_VERDICT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an impartial answer quality evaluator. "
        "Rate Answer A and Answer B on accuracy, completeness, and source usage (1–10 each). "
        "Then give a 2-3 sentence verdict on which is better and why.",
    ),
    (
        "human",
        "Question: {question}\n\n"
        "--- Answer A (Simple RAG) ---\n{answer_a}\n\n"
        "--- Answer B (Agentic RAG) ---\n{answer_b}",
    ),
])


# ── LangGraph agent ───────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def build_agent():
    """Build the CRAG agent once and share it across all pages."""
    _, vs, model = get_resources()

    grader = _GRADE_PROMPT | model | StrOutputParser()
    rewriter = _REWRITE_PROMPT | model | StrOutputParser()
    generator = _GENERATE_PROMPT | model | StrOutputParser()

    def retrieve_node(state: AgentState) -> dict:
        docs = vs.similarity_search(state["messages"][-1].content, k=4)
        return {"documents": docs}

    def grade_documents_node(state: AgentState) -> dict:
        question = state["messages"][-1].content
        relevant = [
            doc for doc in state["documents"]
            if grader
            .invoke({"question": question, "document": doc.page_content})
            .strip()
            .lower()
            .startswith("yes")
        ]
        return {"documents": relevant}

    def rewrite_query_node(state: AgentState) -> dict:
        better = rewriter.invoke({"question": state["messages"][-1].content})
        return {
            "messages": [HumanMessage(content=better)],
            "retries": state.get("retries", 0) + 1,
        }

    def generate_node(state: AgentState) -> dict:
        context = "\n\n".join(
            f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
            for doc in state["documents"]
        )
        answer = generator.invoke({"context": context, "messages": state["messages"]})
        return {"messages": [AIMessage(content=answer)]}

    def route_after_grading(state: AgentState) -> Literal["generate", "rewrite_query"]:
        if state["documents"] or state.get("retries", 0) >= MAX_RETRIES:
            return "generate"
        return "rewrite_query"

    b = StateGraph(AgentState)
    b.add_node("retrieve", retrieve_node)
    b.add_node("grade_documents", grade_documents_node)
    b.add_node("rewrite_query", rewrite_query_node)
    b.add_node("generate", generate_node)
    b.add_edge(START, "retrieve")
    b.add_edge("retrieve", "grade_documents")
    b.add_conditional_edges("grade_documents", route_after_grading)
    b.add_edge("rewrite_query", "retrieve")
    b.add_edge("generate", END)
    return b.compile(checkpointer=MemorySaver())


# ── One-shot runners ──────────────────────────────────────────────────────────

def run_simple_rag(question: str) -> dict:
    """Naive RAG: retrieve → generate.  Returns answer, docs, elapsed time."""
    _, vs, model = get_resources()
    chain = _SIMPLE_PROMPT | model | StrOutputParser()

    t0 = time.perf_counter()
    docs = vs.similarity_search(question, k=4)
    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
        for doc in docs
    )
    answer = chain.invoke({"context": context, "question": question})
    elapsed = time.perf_counter() - t0

    return {"answer": answer, "docs": docs, "docs_count": len(docs), "elapsed": elapsed}


def run_agentic_rag_oneshot(question: str) -> dict:
    """
    CRAG one-shot using a fresh thread (no chat history).
    Returns answer, steps, rewrites count, doc counts, and elapsed time.
    """
    agent = build_agent()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    steps: list[str] = []
    rewrites = 0
    docs_retrieved = 0
    docs_relevant = 0
    final_answer = ""

    t0 = time.perf_counter()

    for event in agent.stream(
        {"messages": [HumanMessage(content=question)], "documents": [], "retries": 0},
        config=config,
        stream_mode="updates",
    ):
        for node_name, node_output in event.items():
            steps.append(node_name)
            if node_name == "retrieve":
                docs_retrieved = len(node_output.get("documents", []))
            elif node_name == "grade_documents":
                docs_relevant = len(node_output.get("documents", []))
            elif node_name == "rewrite_query":
                rewrites += 1
            elif node_name == "generate":
                msgs = node_output.get("messages", [])
                if msgs:
                    final_answer = msgs[-1].content

    return {
        "answer": final_answer,
        "steps": steps,
        "rewrites": rewrites,
        "docs_retrieved": docs_retrieved,
        "docs_relevant": docs_relevant,
        "elapsed": time.perf_counter() - t0,
    }


def get_verdict(question: str, answer_simple: str, answer_agentic: str) -> str:
    """Ask the LLM to compare Simple RAG vs Agentic RAG answers."""
    _, _, model = get_resources()
    chain = _VERDICT_PROMPT | model | StrOutputParser()
    return chain.invoke({
        "question": question,
        "answer_a": answer_simple,
        "answer_b": answer_agentic,
    })
