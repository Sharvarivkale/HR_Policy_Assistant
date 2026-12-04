"""TF-IDF keyword-based retriever for baseline comparison and hybrid search.

Implements sparse lexical retrieval over `DocumentChunk` objects using
scikit-learn's `TfidfVectorizer` (unigrams + bigrams) and cosine similarity.
"""
from __future__ import annotations

from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .chunker import DocumentChunk
from .vector_store import RetrievalResult


@dataclass
class TFIDFRetriever:
    """Sparse TF-IDF index over handbook chunks."""

    vectorizer: TfidfVectorizer
    matrix: object
    chunks: list[DocumentChunk]


def build_tfidf_index(chunks: list[DocumentChunk]) -> TFIDFRetriever:
    """Fit a TF-IDF vectorizer on chunk texts and return a TFIDFRetriever."""
    if not chunks:
        raise ValueError("Cannot build TF-IDF index from zero chunks.")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )
    corpus = [chunk.text for chunk in chunks]
    matrix = vectorizer.fit_transform(corpus)
    return TFIDFRetriever(vectorizer=vectorizer, matrix=matrix, chunks=list(chunks))


def search_tfidf(
    retriever: TFIDFRetriever,
    question: str,
    top_k: int = 3,
    score_threshold: float | None = None,
    exclude_superseded: bool = True,
) -> list[RetrievalResult]:
    """Retrieve top-k chunks matching `question` using TF-IDF cosine similarity."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    query_vec = retriever.vectorizer.transform([cleaned])
    similarities = linear_kernel(query_vec, retriever.matrix).ravel()
    ranked_indices = similarities.argsort()[::-1]

    results: list[RetrievalResult] = []
    for idx in ranked_indices:
        chunk = retriever.chunks[int(idx)]
        score = float(similarities[int(idx)])
        if exclude_superseded and chunk.metadata.get("is_superseded", False):
            continue
        if score_threshold is not None and score < score_threshold:
            continue
        if score <= 0.0:
            continue
        results.append(RetrievalResult(chunk=chunk, score=score, rank=len(results) + 1))
        if len(results) >= top_k:
            break
    return results
