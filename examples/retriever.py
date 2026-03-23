"""
Example: Semantic similarity search against the local ChromaDB collection.

Requires that 02_chunk_embed_ingest.py has been run first to populate the
vector store.  Demonstrates how a query is embedded and matched against stored
document chunks without any LLM generation step.
"""

from dotenv import load_dotenv
import os

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

load_dotenv()

embeddings = OllamaEmbeddings(model=os.getenv("EMBEDDING_MODEL"))

vector_store = Chroma(
    collection_name=os.getenv("COLLECTION_NAME"),
    embedding_function=embeddings,
    persist_directory=os.getenv("DATABASE_LOCATION"),
)

query = "what is LangChain used for?"
query_vector = embeddings.embed_query(query)

results = vector_store.similarity_search_by_vector(query_vector, k=5)

print(f"Query: {query}\n")
for i, doc in enumerate(results, start=1):
    print(f"── Result {i} ──")
    print(f"Source : {doc.metadata.get('source', 'unknown')}")
    print(f"Title  : {doc.metadata.get('title', 'unknown')}")
    print(f"Excerpt: {doc.page_content[:200]}…\n")
