# Agentic RAG — Experiment

> **This is an experimental project** built to understand the practical nuances and differences between standard (naive) RAG and Agentic RAG through hands-on implementation. Each design decision in the code is intentional: the goal is not just a working chatbot, but a clear demonstration of _why_ and _when_ the agentic loop matters.

---

## What Is Being Explored

### Naive RAG
A fixed, linear pipeline with no self-correction:
```
question → embed → retrieve → generate
```
The model generates an answer regardless of whether the retrieved documents actually answer the question. There is no feedback loop.

### Agentic RAG
A self-correcting loop driven by a LangGraph state machine:
```
question → retrieve → grade relevance
               ↑              ↓
          retrieve ← rewrite query   (if docs are not relevant)
                           ↓
                        generate
```
The agent evaluates whether retrieved documents are relevant before generating. If they are not, it reformulates the query and tries again (up to `MAX_RETRIES` times). This makes the system more robust to ambiguous or poorly phrased questions.

### Key Nuances

| Concern | Naive RAG | Agentic RAG |
|---|---|---|
| Hallucination risk | Higher — always generates | Lower — graded context |
| Latency | Lower — single pass | Higher — grading + optional rewrite adds LLM calls |
| Query sensitivity | High — bad query → bad answer | Lower — rewriting mitigates it |
| Observability | None | Step-by-step trace via LangGraph |
| Complexity | Minimal | Requires graph orchestration |

---

## Architecture

### Data pipeline
```
01_scrape_wikipedia.py   — BrightData API → raw JSONL dataset
02_chunk_embed_ingest.py — text splitting → embeddings → ChromaDB
```

### Multi-page Streamlit app
```
app.py          — home / navigation
rag_core.py     — shared models, LangGraph agent, one-shot runners
pages/
  1_Simple_RAG  — naive RAG chat
  2_Agentic_RAG — CRAG chat with live agent step trace
  3_Compare     — side-by-side response and metrics comparison
```

### LangGraph agent graph (CRAG)
```
START
  └─► retrieve           # similarity_search(k=4) from ChromaDB
        └─► grade_documents   # LLM scores each doc: relevant / not relevant
              ├─► generate    # (if ≥1 relevant doc OR max retries reached)
              │     └─► END
              └─► rewrite_query  # (if 0 relevant docs AND retries < MAX_RETRIES)
                    └─► retrieve  (loop)
```

Conversation memory is persisted per browser session via LangGraph's `MemorySaver`, keeping multi-turn context across Streamlit reruns.

---

## Prerequisites

| Tool | Purpose |
|---|---|
| [Python 3.11+](https://www.python.org/) | Runtime |
| [Ollama](https://ollama.com/) | Local LLM & embedding server |
| [BrightData](https://brightdata.com/) | Wikipedia scraping API (step 1 only) |

Pull your chosen Ollama models before running. Any chat model and embedding model supported by Ollama will work — set the names in `.env` after pulling them:
```bash
# pull whatever models you prefer, for example:
ollama pull <your-chat-model>
ollama pull <your-embedding-model>

# list available models
ollama list
```

---

## Setup

```bash
# 1. Clone and install dependencies
git clone <repo-url>
cd AgenticRAG
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
```

Open `.env` and fill in at minimum:

```ini
EMBEDDING_MODEL=<ollama embedding model name>
CHAT_MODEL=<ollama chat model name>
MODEL_PROVIDER=ollama

BRIGHTDATA_API_KEY=<your key>   # only needed for step 1 (scraping)

DATABASE_LOCATION=chroma_db
COLLECTION_NAME=rag_data
DATASET_STORAGE_FOLDER=datasets/
SNAPSHOT_STORAGE_FILE=snapshot.txt
```

To use OpenAI or Anthropic instead of Ollama, comment out the Ollama lines and uncomment the relevant provider block — no code changes are needed because `init_chat_model` resolves the provider from `.env`.

---

## Running the Pipeline

### Step 1 — Scrape Wikipedia
```bash
python 01_scrape_wikipedia.py
```

Requires a `keywords.xlsx` file in the project root with two columns: `Keyword` and `Pages`.

- **First run** — triggers a BrightData crawl job and writes the snapshot ID to `snapshot.txt`.
- **Subsequent runs** — checks whether the crawl is complete and downloads the data to `datasets/data.txt` when ready.

> Skip this step if you already have a JSONL dataset in `datasets/data.txt`.

### Step 2 — Chunk, Embed and Ingest
```bash
python 02_chunk_embed_ingest.py
```

Reads `datasets/data.txt`, splits each article into 1 000-token chunks (200-token overlap), embeds them using the model set in `EMBEDDING_MODEL`, and stores the vectors in ChromaDB at `DATABASE_LOCATION`.

> Re-running this script wipes and rebuilds the vector store from scratch.

### Step 3 — Launch the App
```bash
streamlit run app.py
```

Opens the multi-page Streamlit app at `http://localhost:8501`:

| Page | What it shows |
|---|---|
| **Home** | Project overview and pipeline comparison diagram |
| **Simple RAG** | Chat interface — naive pipeline. Collapsible source panel shows all retrieved documents per response. |
| **Agentic RAG** | Chat interface — CRAG agent. Live step tracker shows which nodes executed (retrieve → grade → rewrite → generate). Sidebar tracks queries, rewrites, and average latency. |
| **Compare** | One-shot view. Same query through both pipelines. Side-by-side responses, metrics table (latency, doc counts, rewrites, response length), and an on-demand AI verdict. |

---

## Standalone Examples

The `examples/` folder contains isolated scripts for exploring individual components without running the full app:

```bash
python examples/chunking.py    # demonstrate text splitting
python examples/embedding.py   # embed a single sentence and inspect the vector
python examples/retriever.py   # raw similarity search against ChromaDB (no LLM)
```

---

## Project Structure

```
AgenticRAG/
├── app.py                      # multi-page Streamlit entry point
├── rag_core.py                 # shared infrastructure: models, agent, one-shot runners, CSS
├── pages/
│   ├── 1_Simple_RAG.py         # naive RAG chat page
│   ├── 2_Agentic_RAG.py        # LangGraph CRAG chat page
│   └── 3_Compare.py            # side-by-side comparison page
├── 01_scrape_wikipedia.py      # pipeline step 1 — scraping
├── 02_chunk_embed_ingest.py    # pipeline step 2 — chunking, embedding, ingestion
├── 03_agentic_chatbot.py       # single-file reference chatbot (standalone)
├── examples/
│   ├── chunking.py
│   ├── embedding.py
│   └── retriever.py
├── datasets/                   # created at runtime by step 1
├── chroma_db/                  # created at runtime by step 2
├── keywords.xlsx               # keyword list for scraping (user-provided)
├── snapshot.txt                # BrightData snapshot ID (created by step 1)
├── .env.example                # environment variable template
├── .env                        # your local config (not committed)
└── requirements.txt
```

---

## Switching Model Providers

`.env` supports three providers out of the box:

| Provider | Required variables |
|---|---|
| Ollama (local) | `CHAT_MODEL`, `EMBEDDING_MODEL`, `MODEL_PROVIDER=ollama` |
| OpenAI | `CHAT_MODEL`, `OPENAI_API_KEY`, `MODEL_PROVIDER=openai` |
| Anthropic | `CHAT_MODEL`, `ANTHROPIC_API_KEY`, `MODEL_PROVIDER=anthropic` |

See `.env.example` for the full template. No code changes are required when switching providers.

---

## Optional: LangSmith Tracing

Uncomment the `LANGSMITH_*` variables in `.env` to enable full LangGraph trace logging in [LangSmith](https://smith.langchain.com/). This lets you inspect every grading decision, rewrite, and retrieved document in a visual timeline — highly recommended when studying the agentic loop behaviour.
