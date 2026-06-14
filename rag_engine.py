"""
RAG Engine — chunking, in-memory vector store with TF-IDF embeddings, BM25 retrieval.
No external vector DB required; swappable with ChromaDB/FAISS in production.
"""
import re
import math
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


# ── Data Models ──────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_name: str
    text: str
    index: int
    token_count: int


@dataclass
class Document:
    id: str
    name: str
    size: int
    chunk_count: int
    preview: str
    chunks: list[Chunk] = field(default_factory=list)


# ── Text Processing ───────────────────────────────────────────────────────────

STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "this","that","these","those","it","its",
}

def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = re.findall(r"\b[a-z][a-z0-9]*\b", text)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]

def chunk_text(text: str, doc_id: str, doc_name: str,
               chunk_size: int = 400, overlap: int = 50) -> list[Chunk]:
    """Split text into overlapping word-level chunks."""
    words = text.split()
    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for i, start in enumerate(range(0, max(len(words), 1), step)):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            break
        text_chunk = " ".join(chunk_words)
        chunks.append(Chunk(
            id=str(uuid.uuid4()),
            doc_id=doc_id,
            doc_name=doc_name,
            text=text_chunk,
            index=i,
            token_count=len(chunk_words),
        ))
    return chunks


# ── TF-IDF Vector Store ───────────────────────────────────────────────────────

class VectorStore:
    """
    Lightweight in-memory TF-IDF + BM25-style retrieval store.
    Production swap: replace with ChromaDB, Pinecone, or FAISS.
    """

    K1 = 1.5   # BM25 term saturation
    B  = 0.75  # BM25 length normalization

    def __init__(self):
        self._chunks: dict[str, Chunk] = {}          # chunk_id → Chunk
        self._doc_chunks: dict[str, list[str]] = defaultdict(list)  # doc_id → [chunk_ids]
        self._tf: dict[str, dict[str, float]] = {}  # chunk_id → {term: tf}
        self._df: dict[str, int] = defaultdict(int)  # term → doc freq
        self._avg_len: float = 0.0
        self._docs: dict[str, Document] = {}

    # ── Indexing ──────────────────────────────────────────────────────────────

    def add_document(self, doc: Document) -> None:
        self._docs[doc.id] = doc
        for chunk in doc.chunks:
            self._index_chunk(chunk)
        self._rebuild_stats()

    def _index_chunk(self, chunk: Chunk) -> None:
        tokens = tokenize(chunk.text)
        freq: dict[str, int] = defaultdict(int)
        for t in tokens:
            freq[t] += 1
        tf = {t: c / len(tokens) for t, c in freq.items()} if tokens else {}
        self._chunks[chunk.id] = chunk
        self._tf[chunk.id] = tf
        self._doc_chunks[chunk.doc_id].append(chunk.id)
        for t in tf:
            self._df[t] += 1

    def _rebuild_stats(self) -> None:
        if self._chunks:
            self._avg_len = sum(c.token_count for c in self._chunks.values()) / len(self._chunks)

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self._docs:
            return False
        chunk_ids = self._doc_chunks.pop(doc_id, [])
        for cid in chunk_ids:
            chunk = self._chunks.pop(cid, None)
            if chunk:
                for term in self._tf.pop(cid, {}):
                    self._df[term] = max(0, self._df[term] - 1)
        self._docs.pop(doc_id, None)
        self._rebuild_stats()
        return True

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_ids: Optional[list[str]] = None,
    ) -> list[tuple[Chunk, float]]:
        """BM25-style retrieval. Returns (chunk, score) sorted descending."""
        q_terms = tokenize(query)
        if not q_terms:
            return []

        n = len(self._chunks)
        if n == 0:
            return []

        candidate_ids = (
            [cid for did in doc_ids for cid in self._doc_chunks.get(did, [])]
            if doc_ids else list(self._chunks.keys())
        )

        scores: dict[str, float] = {}
        for cid in candidate_ids:
            chunk = self._chunks[cid]
            tf_map = self._tf[cid]
            dl = chunk.token_count
            score = 0.0
            for term in q_terms:
                tf = tf_map.get(term, 0.0)
                df = self._df.get(term, 0)
                if df == 0 or tf == 0:
                    continue
                # Absolute IDF — always positive, handles small corpora well
                idf = math.log(1 + (n + 0.5) / (df + 0.5))
                norm_tf = (tf * (self.K1 + 1)) / (
                    tf + self.K1 * (1 - self.B + self.B * dl / max(self._avg_len, 1))
                )
                score += idf * norm_tf
            scores[cid] = score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        # If all scores are 0 (query terms not in index), fall back to top chunks by size
        if all(s == 0 for _, s in ranked):
            fallback = sorted(candidate_ids, key=lambda cid: self._chunks[cid].token_count, reverse=True)[:top_k]
            return [(self._chunks[cid], 0.01) for cid in fallback]

        return [(self._chunks[cid], score) for cid, score in ranked if score > 0]

    # ── Accessors ─────────────────────────────────────────────────────────────

    def get_document(self, doc_id: str) -> Optional[Document]:
        return self._docs.get(doc_id)

    def list_documents(self) -> list[Document]:
        return list(self._docs.values())

    def document_count(self) -> int:
        return len(self._docs)

    def chunk_count(self) -> int:
        return len(self._chunks)


# ── Context Builder ───────────────────────────────────────────────────────────

def build_context(results: list[tuple[Chunk, float]], max_tokens: int = 3000) -> str:
    """Assemble retrieved chunks into a grounded context string."""
    parts = []
    budget = max_tokens
    for chunk, score in results:
        snippet = chunk.text[:budget * 4]  # rough char→token estimate
        parts.append(
            f"[Source: {chunk.doc_name} | Chunk {chunk.index + 1} | relevance {score:.2f}]\n{snippet}"
        )
        budget -= len(snippet) // 4
        if budget <= 0:
            break
    return "\n\n---\n\n".join(parts)
