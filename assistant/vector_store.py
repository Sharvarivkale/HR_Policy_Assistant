"""FAISS vector store creation, persistence, and similarity search.

Uses `faiss.IndexFlatIP` (inner product) over L2-normalized Sentence Transformer
embeddings so every similarity score is exact cosine similarity in [-1.0, 1.0].
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from .chunker import DocumentChunk
from .embeddings import DEFAULT_EMBEDDING_MODEL


@dataclass
class RetrievalResult:
    """A single retrieved chunk paired with its similarity score and rank."""

    chunk: DocumentChunk
    score: float
    rank: int

    @property
    def text(self) -> str:
        return self.chunk.raw_text

    @property
    def metadata(self) -> dict[str, Any]:
        return self.chunk.metadata

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": round(float(self.score), 4),
            "chunk_id": self.chunk.chunk_id,
            "text": self.chunk.raw_text,
            "metadata": dict(self.chunk.metadata),
        }


@dataclass
class FAISSVectorStore:
    """In-memory and serializable FAISS vector database for handbook chunks."""

    index: faiss.Index
    chunks: list[DocumentChunk]
    dimension: int
    model_name: str = DEFAULT_EMBEDDING_MODEL


def create_vector_store(
    chunks: list[DocumentChunk],
    embeddings: np.ndarray,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> FAISSVectorStore:
    """Build a FAISS IndexFlatIP vector store from chunks and their embeddings."""
    if not chunks:
        raise ValueError("Cannot create a vector store with zero chunks.")

    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {vectors.shape}")
    if vectors.shape[0] != len(chunks):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match embedding count ({vectors.shape[0]})."
        )

    dim = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(vectors))
    return FAISSVectorStore(
        index=index,
        chunks=list(chunks),
        dimension=dim,
        model_name=model_name,
    )


def save_vector_store(store: FAISSVectorStore, directory: str | Path) -> Path:
    """Persist a FAISS index and its chunk metadata to disk."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(store.index, str(out_dir / "index.faiss"))
    chunks_payload = [chunk.to_dict() for chunk in store.chunks]
    (out_dir / "chunks.json").write_text(
        json.dumps(chunks_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "store_meta.json").write_text(
        json.dumps(
            {
                "dimension": store.dimension,
                "model_name": store.model_name,
                "num_chunks": len(store.chunks),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_dir


def load_vector_store(directory: str | Path) -> FAISSVectorStore:
    """Load a persisted FAISS index and chunk metadata from disk."""
    in_dir = Path(directory)
    index_path = in_dir / "index.faiss"
    chunks_path = in_dir / "chunks.json"
    meta_path = in_dir / "store_meta.json"

    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            f"Vector store files missing in '{in_dir}'. Expected index.faiss and chunks.json."
        )

    index = faiss.read_index(str(index_path))
    raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = [DocumentChunk.from_dict(item) for item in raw_chunks]

    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return FAISSVectorStore(
        index=index,
        chunks=chunks,
        dimension=int(meta.get("dimension", index.d)),
        model_name=str(meta.get("model_name", DEFAULT_EMBEDDING_MODEL)),
    )


def search_vector_store(
    store: FAISSVectorStore,
    query_embedding: np.ndarray,
    top_k: int = 3,
    score_threshold: float | None = None,
    exclude_superseded: bool = True,
) -> list[RetrievalResult]:
    """Search the FAISS vector store for chunks matching `query_embedding`.

    Args:
        store: Populated `FAISSVectorStore`.
        query_embedding: 2D `(1, dim)` or 1D `(dim,)` float32 vector.
        top_k: Maximum number of results to return.
        score_threshold: Minimum cosine similarity score required (optional).
        exclude_superseded: If True, filter out chunks marked `is_superseded`.

    Returns:
        Sorted list of `RetrievalResult` objects (highest score first).
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    query_vec = np.asarray(query_embedding, dtype=np.float32)
    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)
    if query_vec.shape != (1, store.dimension):
        raise ValueError(
            f"Query embedding shape {query_vec.shape} does not match store dimension (1, {store.dimension})."
        )

    # Fetch extra candidates when filtering superseded policies so top_k active results remain available.
    search_k = min(len(store.chunks), max(top_k * 4, top_k + 10) if exclude_superseded else top_k)
    scores, indices = store.index.search(np.ascontiguousarray(query_vec), search_k)

    results: list[RetrievalResult] = []
    for raw_score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(store.chunks):
            continue
        chunk = store.chunks[int(idx)]
        score = float(raw_score)
        if exclude_superseded and chunk.metadata.get("is_superseded", False):
            continue
        if score_threshold is not None and score < score_threshold:
            continue
        results.append(
            RetrievalResult(
                chunk=chunk,
                score=score,
                rank=len(results) + 1,
            )
        )
        if len(results) >= top_k:
            break

    return results
