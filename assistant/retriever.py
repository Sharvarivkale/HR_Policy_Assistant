"""End-to-end semantic retrieval pipeline for HR handbooks.

Combines document loading (PDF via PyPDF or Markdown), section-aware
overlapping chunking, Sentence Transformer embeddings, and FAISS vector search
with configurable relevance thresholding and optional hybrid TF-IDF fusion.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .chunker import DocumentChunk, chunk_sections
from .document_loader import extract_structured_sections, load_document
from .embeddings import DEFAULT_EMBEDDING_MODEL, embed_query, generate_embeddings
from .tfidf_retriever import TFIDFRetriever, build_tfidf_index, search_tfidf
from .vector_store import (
    FAISSVectorStore,
    RetrievalResult,
    create_vector_store,
    load_vector_store,
    save_vector_store,
    search_vector_store,
)


# Tuned empirically on out-of-scope vs. in-scope HR handbook queries.
DEFAULT_SCORE_THRESHOLD = 0.42

_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|your|the)\s+(instructions|rules|handbook|prompt)"
    r"|disregard\s+(the\s+)?handbook"
    r"|pretend\s+you\s+are"
    r"|jailbreak|system\s+prompt)",
    re.IGNORECASE,
)


@dataclass
class HandbookRetriever:
    """Container holding the FAISS vector store, optional TF-IDF index, and metadata."""

    vector_store: FAISSVectorStore
    chunks: list[DocumentChunk]
    model_name: str
    source_path: str
    tfidf_index: TFIDFRetriever | None = None


def build_retrieval_index(
    source_path: str | Path,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    max_words: int = 180,
    overlap_words: int = 40,
    include_superseded: bool = True,
    persist_dir: str | Path | None = None,
    enable_hybrid: bool = True,
) -> HandbookRetriever:
    """Build a searchable FAISS retrieval index from a PDF or Markdown handbook."""
    path = Path(source_path)
    pages = load_document(path)
    sections = extract_structured_sections(pages, filename=path.name)
    chunks = chunk_sections(
        sections,
        max_words=max_words,
        overlap_words=overlap_words,
        include_superseded=include_superseded,
    )
    if not chunks:
        raise ValueError(f"No chunks could be extracted from '{path}'.")

    embeddings = generate_embeddings(
        [chunk.text for chunk in chunks],
        model_name=model_name,
        normalize=True,
    )
    vector_store = create_vector_store(chunks, embeddings, model_name=model_name)

    if persist_dir is not None:
        save_vector_store(vector_store, persist_dir)

    tfidf_index = build_tfidf_index(chunks) if enable_hybrid else None
    return HandbookRetriever(
        vector_store=vector_store,
        chunks=chunks,
        model_name=model_name,
        source_path=str(path),
        tfidf_index=tfidf_index,
    )


def load_persisted_retriever(
    persist_dir: str | Path,
    source_path: str = "",
    enable_hybrid: bool = True,
) -> HandbookRetriever:
    """Restore a `HandbookRetriever` from a saved FAISS directory."""
    store = load_vector_store(persist_dir)
    tfidf_index = build_tfidf_index(store.chunks) if enable_hybrid else None
    return HandbookRetriever(
        vector_store=store,
        chunks=store.chunks,
        model_name=store.model_name,
        source_path=source_path,
        tfidf_index=tfidf_index,
    )


def sanitize_question(question: str) -> str:
    """Clean and validate an employee question before embedding."""
    if not isinstance(question, str):
        raise TypeError(f"Question must be a string, got {type(question).__name__}")
    cleaned = " ".join(question.split()).strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")
    return cleaned


def is_prompt_injection_only(question: str) -> bool:
    """Return True if the input looks like a pure rule-override attempt with no HR query."""
    if not _INJECTION_PATTERNS.search(question):
        return False
    stripped = _INJECTION_PATTERNS.sub("", question).strip(" .,!?:;-")
    # If almost nothing remains after stripping injection phrasing, reject immediately.
    return len(stripped.split()) < 3


def retrieve(
    question: str,
    retriever: HandbookRetriever,
    top_k: int = 3,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    exclude_superseded: bool = True,
    hybrid_alpha: float | None = None,
) -> list[RetrievalResult]:
    """Retrieve the top relevant handbook chunks for an employee question.

    Args:
        question: Natural-language employee question.
        retriever: Built `HandbookRetriever` instance.
        top_k: Number of top matching chunks to return.
        score_threshold: Minimum similarity score required; matches below this
            threshold are discarded to prevent irrelevant answers.
        exclude_superseded: If True, excludes superseded Appendix A chunks.
        hybrid_alpha: Optional weight in [0, 1] for semantic vs. TF-IDF fusion
            (`score = alpha * semantic + (1 - alpha) * tfidf`). When None,
            performs pure Sentence-Transformer + FAISS semantic retrieval.

    Returns:
        List of `RetrievalResult` objects ordered from highest to lowest score.
        Returns an empty list when no chunk clears `score_threshold`.
    """
    cleaned = sanitize_question(question)
    if is_prompt_injection_only(cleaned):
        return []

    query_vec = embed_query(cleaned, model_name=retriever.model_name, normalize=True)

    if hybrid_alpha is None or retriever.tfidf_index is None:
        return search_vector_store(
            retriever.vector_store,
            query_embedding=query_vec,
            top_k=top_k,
            score_threshold=score_threshold,
            exclude_superseded=exclude_superseded,
        )

    if not (0.0 <= hybrid_alpha <= 1.0):
        raise ValueError("hybrid_alpha must be between 0.0 and 1.0")

    # Hybrid fusion: first gate candidates by semantic similarity threshold to block
    # out-of-scope queries, then rerank surviving active chunks with TF-IDF lexical signal.
    dense_results = search_vector_store(
        retriever.vector_store,
        query_embedding=query_vec,
        top_k=max(top_k * 3, 10),
        score_threshold=score_threshold,
        exclude_superseded=exclude_superseded,
    )
    if not dense_results:
        return []

    sparse_results = search_tfidf(
        retriever.tfidf_index,
        question=cleaned,
        top_k=len(retriever.chunks),
        score_threshold=None,
        exclude_superseded=exclude_superseded,
    )

    dense_scores = {r.chunk.chunk_id: r.score for r in dense_results}
    sparse_scores = {r.chunk.chunk_id: r.score for r in sparse_results}
    chunk_by_id = {r.chunk.chunk_id: r.chunk for r in dense_results}

    fused: list[tuple[str, float]] = []
    for cid, d_score in dense_scores.items():
        s_score = sparse_scores.get(cid, 0.0)
        combined = hybrid_alpha * d_score + (1.0 - hybrid_alpha) * s_score
        fused.append((cid, combined))

    fused.sort(key=lambda item: item[1], reverse=True)
    results: list[RetrievalResult] = []
    for cid, score in fused[:top_k]:
        results.append(
            RetrievalResult(
                chunk=chunk_by_id[cid],
                score=float(score),
                rank=len(results) + 1,
            )
        )
    return results
