"""
Example: RecursiveCharacterTextSplitter with a small chunk size.

Demonstrates how LangChain splits long text into overlapping chunks
before embedding and storing them in the vector store.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Source: https://python.langchain.com/docs/introduction/
sample_text = """
LangChain is a framework for developing applications powered by large language models (LLMs).

LangChain simplifies every stage of the LLM application lifecycle:

Development: Build your applications using LangChain's open-source components and third-party
integrations. Use LangGraph to build stateful agents with first-class streaming and
human-in-the-loop support.

Productionization: Use LangSmith to inspect, monitor and evaluate your applications, so that
you can continuously optimize and deploy with confidence.

Deployment: Turn your LangGraph applications into production-ready APIs and Assistants with
LangGraph Platform.

The LangChain framework consists of multiple open-source libraries:
- langchain-core: Base abstractions for chat models and other components.
- langchain: Chains, agents, and retrieval strategies.
- langchain-community: Third-party integrations that are community maintained.
- langgraph: Orchestration framework for stateful, multi-step agent workflows.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    length_function=len,
    is_separator_regex=False,
)

chunks = splitter.create_documents([sample_text])

print(f"Total chunks: {len(chunks)}")
for i, chunk in enumerate(chunks):
    print(f"\n── Chunk {i + 1} ──\n{chunk.page_content}")
