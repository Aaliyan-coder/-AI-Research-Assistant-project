"""
AI Research Assistant — FastAPI Backend
Uses GPT4All local API server (OpenAI-compatible at localhost:4891)
No external API key required — 100% local & offline.
"""
import os
import uuid
import asyncio
import json
from typing import AsyncIterator, Optional

import httpx
from openai import AsyncOpenAI
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

from rag_engine import VectorStore, Document, build_context, chunk_text
from ingestion import extract_text, preview

# ── Config ─────────────────────────────────────────────────────────────────────

GPT4ALL_BASE_URL = "http://localhost:4891/v1"

# GPT4All API server — no real key needed, but openai client requires a value
client = AsyncOpenAI(
    base_url=GPT4ALL_BASE_URL,
    api_key="gpt4all-local",
)

# ── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Research Assistant (GPT4All)",
    description="Local RAG system powered by GPT4All — no internet required.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = VectorStore()

# ── Request / Response Models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    doc_ids: Optional[list[str]] = None   # None = search all docs
    top_k: int = 5
    stream: bool = True


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    doc_count: int


# ── Helpers ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a rigorous research assistant. Your job is to answer questions using ONLY the document excerpts provided as context.

Rules:
- Ground every claim in the provided context. Quote or paraphrase specific passages.
- If the context does not contain enough information, say so explicitly — do not hallucinate.
- Structure longer answers with clear paragraphs. Use bullet points sparingly.
- Cite sources inline like: (Source: filename, Chunk N)
- Be concise, precise, and scholarly in tone."""


def _build_user_message(question: str, context: str) -> str:
    return f"""<context>
{context}
</context>

Question: {question}"""


async def _get_loaded_model() -> str:
    """Fetch the currently loaded model name from GPT4All API server."""
    try:
        async with httpx.AsyncClient(timeout=5) as http:
            resp = await http.get(f"{GPT4ALL_BASE_URL}/models")
            if resp.status_code == 200:
                models = resp.json().get("data", [])
                if models:
                    return models[0]["id"]
    except Exception:
        pass
    # Fallback — GPT4All often accepts any string when a model is loaded
    return "gpt4all"


async def _stream_gpt4all(question: str, context: str) -> AsyncIterator[str]:
    """Yield SSE-formatted tokens from GPT4All local API server."""
    user_msg = _build_user_message(question, context)
    model_id = await _get_loaded_model()

    try:
        stream = await client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=512,   # keep low for 7.4 GB RAM
            temperature=0.7,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {delta}\n\n"
    except Exception as e:
        yield f"data: ⚠️ GPT4All error: {str(e)}\n\n"
        yield "data: Make sure GPT4All app is running with API Server enabled.\n\n"

    yield "data: [DONE]\n\n"


async def _query_gpt4all(question: str, context: str) -> str:
    """Non-streaming query to GPT4All."""
    user_msg = _build_user_message(question, context)
    model_id = await _get_loaded_model()

    response = await client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        max_tokens=512,
        temperature=0.7,
        stream=False,
    )
    return response.choices[0].message.content


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "backend": "GPT4All (local)",
        "documents": store.document_count(),
        "chunks": store.chunk_count(),
    }


@app.get("/status")
async def gpt4all_status():
    """Check if the GPT4All API server is reachable and which model is loaded."""
    try:
        async with httpx.AsyncClient(timeout=5) as http:
            resp = await http.get(f"{GPT4ALL_BASE_URL}/models")
            if resp.status_code == 200:
                models = resp.json().get("data", [])
                return {
                    "gpt4all_server": "online",
                    "loaded_models": [m["id"] for m in models],
                }
    except Exception as e:
        return {
            "gpt4all_server": "offline",
            "error": str(e),
            "fix": "Open GPT4All app → Settings → Enable API Server",
        }


@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    """Ingest a document: extract text → chunk → index in vector store."""
    MAX_SIZE = 10 * 1024 * 1024  # 10 MB
    content = await file.read()
    if len(content) > MAX_SIZE:
        raise HTTPException(413, "File too large (max 10 MB)")

    try:
        text = extract_text(file.filename or "upload", content)
    except ValueError as e:
        raise HTTPException(422, str(e))

    if not text.strip():
        raise HTTPException(422, "Could not extract any text from this file.")

    doc_id = str(uuid.uuid4())
    chunks = chunk_text(text, doc_id, file.filename or "upload")

    doc = Document(
        id=doc_id,
        name=file.filename or "upload",
        size=len(content),
        chunk_count=len(chunks),
        preview=preview(text),
        chunks=chunks,
    )
    store.add_document(doc)

    return {
        "id": doc_id,
        "name": doc.name,
        "size": doc.size,
        "chunk_count": doc.chunk_count,
        "preview": doc.preview,
    }


@app.get("/documents")
async def list_documents():
    docs = store.list_documents()
    return [
        {
            "id": d.id,
            "name": d.name,
            "size": d.size,
            "chunk_count": d.chunk_count,
            "preview": d.preview,
        }
        for d in docs
    ]


@app.delete("/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: str):
    if not store.remove_document(doc_id):
        raise HTTPException(404, "Document not found")


@app.post("/query")
async def query(req: QueryRequest):
    """
    RAG query endpoint — powered by GPT4All local server.
    If stream=True  → Server-Sent Events stream
    If stream=False → JSON response
    """
    if store.document_count() == 0:
        raise HTTPException(400, "No documents indexed. Upload a document first.")

    results = store.search(req.question, top_k=req.top_k, doc_ids=req.doc_ids)
    if not results:
        raise HTTPException(404, "No relevant content found for this query.")

    context = build_context(results)
    sources = [
        {
            "doc_id": chunk.doc_id,
            "doc_name": chunk.doc_name,
            "chunk_index": chunk.index,
            "score": round(score, 3),
            "snippet": chunk.text[:200] + "…" if len(chunk.text) > 200 else chunk.text,
        }
        for chunk, score in results
    ]

    if req.stream:
        return StreamingResponse(
            _stream_gpt4all(req.question, context),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Sources": str(len(sources)),
            },
        )
    else:
        answer = await _query_gpt4all(req.question, context)
        return QueryResponse(
            answer=answer,
            sources=sources,
            doc_count=store.document_count(),
        )


@app.get("/documents/{doc_id}/chunks")
async def get_chunks(doc_id: str, limit: int = Query(10, ge=1, le=50)):
    doc = store.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return [
        {"index": c.index, "token_count": c.token_count, "text": c.text[:300]}
        for c in doc.chunks[:limit]
    ]
