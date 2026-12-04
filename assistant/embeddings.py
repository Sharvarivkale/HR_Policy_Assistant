"""Embedding generation using Sentence Transformers.

Uses a single shared SentenceTransformer model for both document chunks and
employee queries, producing L2-normalized float32 vectors suitable for exact
cosine similarity search in FAISS.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model by name."""
    if not model_name or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def generate_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
    normalize: bool = True,
) -> np.ndarray:
    """Convert a list of text strings into a 2D float32 numpy array of embeddings.

    Args:
        texts: Non-empty sequence of strings to encode.
        model_name: HuggingFace / SentenceTransformer model identifier.
        batch_size: Encoding batch size.
        normalize: If True, L2-normalize vectors so inner product equals cosine similarity.

    Returns:
        Array of shape `(len(texts), embedding_dim)` with dtype `float32`.
    """
    if not texts:
        raise ValueError("Cannot generate embeddings for an empty list of texts.")

    model = load_embedding_model(model_name)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(
    question: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    normalize: bool = True,
) -> np.ndarray:
    """Encode a single employee question into a 2D `(1, dim)` float32 vector."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")
    return generate_embeddings([cleaned], model_name=model_name, batch_size=1, normalize=normalize)
