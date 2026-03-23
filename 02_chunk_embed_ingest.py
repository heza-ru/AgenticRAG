"""
Step 2 — Chunk, embed and ingest scraped Wikipedia articles into ChromaDB.

Each JSON-line in datasets/data.txt is split into overlapping text chunks,
converted to vector embeddings via Ollama, then stored in a local Chroma
collection for retrieval in step 3.
"""

from dotenv import load_dotenv
import os
import json
import shutil
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ── Embeddings model ───────────────────────────────────────────────────────────

embeddings = OllamaEmbeddings(model=os.getenv("EMBEDDING_MODEL"))

# ── Vector store — wipe and re-create on each run ─────────────────────────────

db_path = os.getenv("DATABASE_LOCATION")

if os.path.exists(db_path):
    shutil.rmtree(db_path)
    print(f"Cleared existing vector store at {db_path}")

vector_store = Chroma(
    collection_name=os.getenv("COLLECTION_NAME"),
    embedding_function=embeddings,
    persist_directory=db_path,
)

# ── Text splitter — 1 000-token chunks with 200-token overlap ─────────────────
# Overlap ensures context is not lost at chunk boundaries.

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

# ── Parse raw JSON-lines dataset ──────────────────────────────────────────────

data_path = os.getenv("DATASET_STORAGE_FOLDER") + "data.txt"


def load_jsonl(file_path: str) -> list[dict]:
    records = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


articles = load_jsonl(data_path)
print(f"Loaded {len(articles)} articles from {data_path}")

# ── Chunk, embed and ingest ────────────────────────────────────────────────────

for idx, article in enumerate(articles, start=1):
    url = article.get("url", "unknown")
    title = article.get("title", "untitled")
    raw_text = article.get("raw_text", "")

    if not raw_text:
        print(f"  [{idx}/{len(articles)}] Skipping empty article: {title}")
        continue

    chunks = text_splitter.create_documents(
        [raw_text],
        metadatas=[{"source": url, "title": title}],
    )

    uuids = [str(uuid4()) for _ in chunks]
    vector_store.add_documents(documents=chunks, ids=uuids)

    print(f"  [{idx}/{len(articles)}] Ingested {len(chunks)} chunks — {url}")

print(f"\nDone. Vector store saved to {db_path}")
