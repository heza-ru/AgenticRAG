"""
Example: Generating a vector embedding for a single sentence with Ollama.

Embeddings convert text into a high-dimensional float vector that captures
semantic meaning.  Similar texts produce vectors that are close together in
vector space, which is what powers similarity search in the RAG pipeline.
"""

from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="nomic-embed-text")

text = "LangChain is a framework for developing applications powered by large language models."
vector = embeddings.embed_query(text)

print(f"Text : {text}")
print(f"Dimensions : {len(vector)}")
print(f"First 5 values: {vector[:5]}")
