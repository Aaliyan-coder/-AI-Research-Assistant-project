# AI Research Assistant — Full-Stack RAG Application

A production-grade Retrieval-Augmented Generation (RAG) system for querying documents
in natural language. Built with FastAPI, BM25 retrieval, and Claude claude-sonnet-4-6.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         FRONTEND                             │
│   Vanilla HTML/JS  ·  Tabler Icons  ·  SSE Streaming        │
│   localhost:3000                                             │
└───────────────────────┬─────────────────────────────────────┘
                        │ REST + SSE
┌───────────────────────▼─────────────────────────────────────┐
│                      FastAPI BACKEND                         │
│   localhost:8765                                             │
│                                                              │
│  POST /documents     ──▶  ingestion.py                      │
│    extract_text()          PDF · TXT · MD · CSV              │
│    chunk_text()            400-word chunks, 50-word overlap   │
│                                                              │
│  POST /query         ──▶  rag_engine.py                     │
│    VectorStore.search()    BM25 ranking over indexed chunks  │
│    build_context()         Top-k chunks → context string     │
│    Anthropic API   ──▶    claude-sonnet-4-6 + system prompt  │
│    StreamingResponse ──▶  SSE token stream to client        │
└─────────────────────────────────────────────────────────────┘
```

## RAG Pipeline

```
Document Upload
      │
      ▼
 extract_text()          ← pypdf for PDFs, UTF-8 for text
      │
      ▼
  chunk_text()           ← 400-word windows, 50-word overlap
      │                     preserves cross-boundary context
      ▼
 VectorStore.add()       ← TF-IDF indexing per chunk
      │                     term → document frequency tracking
      ▼
  [Index Ready]

Query Time
      │
      ▼
 VectorStore.search()    ← BM25 scoring:
      │                     score = Σ IDF(t) × TF_norm(t, chunk)
      │                     with length normalization (b=0.75)
      ▼
 build_context()         ← top-k chunks → formatted context
      │                     with source attribution per chunk
      ▼
 Anthropic API           ← system prompt + context + question
      │                     claude-sonnet-4-6, streaming
      ▼
 SSE stream → client     ← tokens arrive in real-time
```

## Tech Stack

| Layer        | Technology              | Why                                      |
|--------------|-------------------------|------------------------------------------|
| Frontend     | Vanilla HTML/JS/CSS     | Zero build tooling, runs anywhere        |
| Backend      | FastAPI + uvicorn       | Async, auto OpenAPI docs, production-ready|
| Retrieval    | BM25 (custom)           | Fast, explainable, no GPU needed         |
| Generation   | Anthropic claude-sonnet-4-6   | Best-in-class reasoning + grounding      |
| PDF parsing  | pypdf                   | Pure Python, no system deps              |
| Embeddings   | TF-IDF (swap-ready)     | Replace with `text-embedding-3-small`    |

## Skills Demonstrated

- **NLP**: tokenization, stopword removal, TF-IDF scoring
- **RAG**: chunking strategy, retrieval, context injection, grounding
- **Vector Databases**: in-memory store (swappable with ChromaDB/FAISS)
- **Embeddings**: BM25 as a sparse embedding baseline
- **LLM Integration**: Anthropic SDK, streaming API, system prompts
- **Web Development**: REST API design, SSE streaming, responsive UI

## Quick Start

```bash
# 1. Set your API key
export ANTHROPIC_API_KEY=sk-ant-...

# 2. Start everything
chmod +x start.sh && ./start.sh

# 3. Open the app
open http://localhost:3000

# 4. API docs (Swagger UI)
open http://localhost:8765/docs
```

## API Reference

### Upload a document
```bash
curl -X POST http://localhost:8765/documents \
  -F "file=@paper.pdf"
```
Response: `{ "id": "...", "name": "paper.pdf", "chunk_count": 42, "preview": "..." }`

### List documents
```bash
curl http://localhost:8765/documents
```

### Query (streaming)
```bash
curl -X POST http://localhost:8765/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the main findings?","stream":false}' | jq
```

### Query (SSE stream)
```bash
curl -X POST http://localhost:8765/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Summarize the methodology","stream":true}'
```

### Delete a document
```bash
curl -X DELETE http://localhost:8765/documents/{id}
```

### Health check
```bash
curl http://localhost:8765/health
```

## Production Upgrades

### Swap retrieval for dense vectors (ChromaDB)

```python
# In rag_engine.py, replace VectorStore with:
import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./chroma_db")
ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.environ["OPENAI_API_KEY"],
    model_name="text-embedding-3-small"
)
collection = client.get_or_create_collection("research", embedding_function=ef)

# Add chunks:
collection.add(documents=[c.text for c in chunks], ids=[c.id for c in chunks])

# Query:
results = collection.query(query_texts=[question], n_results=5)
```

### Add persistence (SQLite)
```python
import sqlite3
# Store doc metadata + chunk text in SQLite
# Keep VectorStore index in memory, rebuild on startup from DB
```

### Add authentication
```python
from fastapi.security import HTTPBearer
# Add per-user document namespacing with doc_owner field
```

## Project Structure

```
research_assistant/
├── start.sh                 # One-command launcher
├── README.md
├── backend/
│   ├── main.py              # FastAPI app + all routes
│   ├── rag_engine.py        # BM25 VectorStore + chunker
│   ├── ingestion.py         # PDF + text extraction
│   └── requirements.txt
└── frontend/
    └── index.html           # Complete SPA (no build step)
```
