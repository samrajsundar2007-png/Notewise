"""Chunking, local embeddings (all-MiniLM-L6-v2), and multi-document vector search."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import numpy as np

from core.loader import LoadedDocument, PageContent

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 80

# Shared singleton embedding model so it loads only once across threads/tabs.
_MODEL_LOCK = threading.Lock()
_EMBEDDER = None


def get_embedder():
    """Lazily load and cache the sentence-transformers embedding model on CPU."""
    global _EMBEDDER
    if _EMBEDDER is None:
        with _MODEL_LOCK:
            if _EMBEDDER is None:
                from sentence_transformers import SentenceTransformer

                _EMBEDDER = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    return _EMBEDDER


@dataclass
class Chunk:
    """A single chunk belonging strictly to one page of one document."""

    doc_name: str
    page: int
    chunk_id: str
    text: str

    def to_dict(self) -> dict:
        return {
            "doc_name": self.doc_name,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "text": self.text,
        }


@dataclass
class SearchResult:
    """One retrieved chunk paired with its cosine similarity score."""

    chunk: Chunk
    score: float

    @property
    def doc_name(self) -> str:
        return self.chunk.doc_name

    @property
    def page(self) -> int:
        return self.chunk.page

    @property
    def text(self) -> str:
        return self.chunk.text


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences while preserving clean whitespace."""
    normalized = re.sub(r"[ \t]+", " ", text)
    normalized = re.sub(r"\n{2,}", "\n", normalized).strip()
    if not normalized:
        return []
    # Split on sentence-ending punctuation followed by whitespace, or on newlines.
    parts = re.split(r"(?<=[.!?])\s+|\n+", normalized)
    return [p.strip() for p in parts if p.strip()]


def chunk_page_text(
    text: str,
    doc_name: str,
    page: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split a single page's text into ~500-char chunks with ~80-char overlap.

    Prefers sentence boundaries so ideas are not cut awkwardly. Chunks never
    cross pages or documents.
    """
    sentences = _split_into_sentences(text)
    if not sentences:
        return []

    # Break any unusually long single sentence into word-level segments.
    units: list[str] = []
    for sent in sentences:
        if len(sent) <= chunk_size:
            units.append(sent)
        else:
            words = sent.split()
            buf = ""
            for w in words:
                candidate = f"{buf} {w}".strip()
                if buf and len(candidate) > chunk_size:
                    units.append(buf)
                    buf = w
                else:
                    buf = candidate
            if buf:
                units.append(buf)

    chunks_text: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        add_len = len(unit) + (1 if current_units else 0)
        if current_units and current_len + add_len > chunk_size:
            chunks_text.append(" ".join(current_units))
            # Build overlap from trailing units up to `overlap` characters.
            overlap_units: list[str] = []
            overlap_len = 0
            for prev in reversed(current_units):
                if overlap_len + len(prev) + (1 if overlap_units else 0) > overlap and overlap_units:
                    break
                overlap_units.insert(0, prev)
                overlap_len += len(prev) + (1 if len(overlap_units) > 1 else 0)
                if overlap_len >= overlap:
                    break
            current_units = overlap_units
            current_len = sum(len(u) for u in current_units) + max(0, len(current_units) - 1)

        current_units.append(unit)
        current_len += len(unit) + (1 if len(current_units) > 1 else 0)

    if current_units:
        final_text = " ".join(current_units)
        # Avoid creating a tiny duplicate tail chunk identical to the end of the previous chunk.
        if not chunks_text or final_text != chunks_text[-1]:
            chunks_text.append(final_text)

    chunks: list[Chunk] = []
    for idx, chunk_str in enumerate(chunks_text, start=1):
        chunk_id = f"{doc_name}::p{page}::c{idx}"
        chunks.append(Chunk(doc_name=doc_name, page=page, chunk_id=chunk_id, text=chunk_str))
    return chunks


class DocumentIndex:
    """Single in-memory cosine-similarity vector index across multiple PDFs."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.documents: dict[str, LoadedDocument] = {}
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self._lock = threading.Lock()

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        """Compute L2-normalized embeddings so cosine similarity is a dot product."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        embedder = get_embedder()
        vecs = embedder.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def add_document(self, doc: LoadedDocument) -> int:
        """Chunk, embed, and add (or replace) a document atomically.

        If embedding fails, previously loaded documents remain untouched.
        """
        new_chunks: list[Chunk] = []
        for page_obj in doc.pages:
            new_chunks.extend(
                chunk_page_text(
                    page_obj.text,
                    doc_name=doc.doc_name,
                    page=page_obj.page,
                    chunk_size=self.chunk_size,
                    overlap=self.chunk_overlap,
                )
            )

        if not new_chunks:
            raise ValueError(f"'{doc.doc_name}' produced no text chunks.")

        new_vecs = self._embed_texts([c.text for c in new_chunks])

        with self._lock:
            # Remove any existing version of the same document name first.
            if doc.doc_name in self.documents and self.embeddings is not None:
                keep_idx = [i for i, c in enumerate(self.chunks) if c.doc_name != doc.doc_name]
                self.chunks = [self.chunks[i] for i in keep_idx]
                self.embeddings = self.embeddings[keep_idx] if keep_idx else None

            self.documents[doc.doc_name] = doc
            self.chunks.extend(new_chunks)
            if self.embeddings is None or len(self.embeddings) == 0:
                self.embeddings = new_vecs
            else:
                self.embeddings = np.vstack([self.embeddings, new_vecs])

        return len(new_chunks)

    def remove_document(self, doc_name: str) -> bool:
        """Remove a document and all of its chunks/embeddings from the index."""
        with self._lock:
            if doc_name not in self.documents:
                return False
            del self.documents[doc_name]
            keep_idx = [i for i, c in enumerate(self.chunks) if c.doc_name != doc_name]
            self.chunks = [self.chunks[i] for i in keep_idx]
            if keep_idx and self.embeddings is not None:
                self.embeddings = self.embeddings[keep_idx]
            else:
                self.embeddings = None
            return True

    def list_documents(self) -> list[dict]:
        """Return summary rows for all loaded documents."""
        with self._lock:
            counts: dict[str, int] = {}
            for chunk in self.chunks:
                counts[chunk.doc_name] = counts.get(chunk.doc_name, 0) + 1
            rows = []
            for name in sorted(self.documents):
                doc = self.documents[name]
                rows.append(
                    {
                        "doc_name": doc.doc_name,
                        "pages": doc.num_pages,
                        "chunks": counts.get(doc.doc_name, 0),
                        "chars": doc.total_chars,
                    }
                )
            return rows

    def get_document(self, doc_name: str) -> LoadedDocument | None:
        with self._lock:
            return self.documents.get(doc_name)

    def get_doc_names(self) -> list[str]:
        with self._lock:
            return sorted(self.documents.keys())

    def get_doc_chunks(self, doc_name: str | None = None) -> list[Chunk]:
        """Return chunks for one document, or all chunks when doc_name is None."""
        with self._lock:
            if doc_name is None:
                return list(self.chunks)
            return [c for c in self.chunks if c.doc_name == doc_name]

    def get_doc_pages(self, doc_name: str) -> list[PageContent]:
        with self._lock:
            doc = self.documents.get(doc_name)
            return list(doc.pages) if doc else []

    def search(
        self,
        question: str,
        top_k: int = 4,
        doc_filter: str | list[str] | None = None,
    ) -> list[SearchResult]:
        """Search across all indexed documents (or an optional subset).

        Returns up to `top_k` SearchResult items ordered by cosine similarity.
        """
        query = (question or "").strip()
        if not query:
            return []

        with self._lock:
            if not self.chunks or self.embeddings is None or len(self.chunks) == 0:
                return []

            if doc_filter is None:
                candidate_indices = list(range(len(self.chunks)))
            elif isinstance(doc_filter, str):
                allowed = {doc_filter}
                candidate_indices = [i for i, c in enumerate(self.chunks) if c.doc_name in allowed]
            else:
                allowed = set(doc_filter)
                candidate_indices = [i for i, c in enumerate(self.chunks) if c.doc_name in allowed]

            if not candidate_indices:
                return []

            cand_embeddings = self.embeddings[candidate_indices]
            cand_chunks = [self.chunks[i] for i in candidate_indices]

        query_vec = self._embed_texts([query])[0]
        scores = np.dot(cand_embeddings, query_vec)

        k = min(top_k, len(scores))
        top_local = np.argsort(scores)[::-1][:k]

        results: list[SearchResult] = []
        for idx in top_local:
            results.append(SearchResult(chunk=cand_chunks[int(idx)], score=float(scores[int(idx)])))
        return results
