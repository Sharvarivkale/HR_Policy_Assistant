"""End-to-end Retrieval-Augmented Generation (RAG) answer pipeline for Day 3.

Connects the Day 2 semantic/hybrid retriever (`assistant.retriever`) with the
grounded Ollama / OpenAI-compatible LLM service (`assistant.llm`) while
enforcing configurable similarity thresholds, strict source metadata attribution
(chapter, section, page numbers), and explicit separation between
insufficient-context refusals (`"Please ask HR"`) and technical service errors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from .llm import (
    LLMConfig,
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaLLMService,
    REFUSAL_TEXT,
    get_llm_config,
)
from .retriever import (
    DEFAULT_SCORE_THRESHOLD,
    HandbookRetriever,
    build_retrieval_index,
    is_prompt_injection_only,
    retrieve,
)
from .vector_store import RetrievalResult


DEFAULT_TOP_K = 3
DEFAULT_HYBRID_ALPHA = 0.75


@dataclass(frozen=True)
class RAGConfig:
    """Configurable retrieval and generation settings for the RAG pipeline."""

    top_k: int = DEFAULT_TOP_K
    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    hybrid_alpha: float | None = DEFAULT_HYBRID_ALPHA
    exclude_superseded: bool = True
    max_context_chunks: int = DEFAULT_TOP_K


@dataclass(frozen=True)
class SourceReference:
    """Verified handbook source citation derived solely from retrieved chunk metadata."""

    chapter: str | None
    section: str | None
    section_id: str | None
    page_number: int | None
    page_numbers: list[int]
    filename: str | None
    chunk_id: str
    score: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RAGResponse:
    """Structured output returned by `RAGPipeline.ask()`."""

    answer: str
    section: str | None
    sources: list[SourceReference] = field(default_factory=list)
    status: str = "answered"
    error: str | None = None
    error_type: str | None = None
    model: str | None = None
    retrieved_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "section": self.section,
            "sources": [src.to_dict() for src in self.sources],
            "status": self.status,
            "error": self.error,
            "error_type": self.error_type,
            "model": self.model,
            "retrieved_count": self.retrieved_count,
        }


def _parse_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def get_rag_config(
    top_k: int | None = None,
    score_threshold: float | None = None,
    hybrid_alpha: float | None = DEFAULT_HYBRID_ALPHA,
    exclude_superseded: bool = True,
    max_context_chunks: int | None = None,
) -> RAGConfig:
    """Build `RAGConfig` from explicit overrides or environment variables."""
    resolved_top_k = top_k if top_k is not None else _parse_int_env("RAG_TOP_K", DEFAULT_TOP_K)
    resolved_threshold = (
        score_threshold
        if score_threshold is not None
        else _parse_float_env("RAG_SCORE_THRESHOLD", DEFAULT_SCORE_THRESHOLD)
    )
    resolved_alpha = hybrid_alpha
    if hybrid_alpha == DEFAULT_HYBRID_ALPHA and os.environ.get("RAG_HYBRID_ALPHA", "").strip():
        raw_alpha = os.environ["RAG_HYBRID_ALPHA"].strip().lower()
        resolved_alpha = None if raw_alpha == "none" else _parse_float_env("RAG_HYBRID_ALPHA", DEFAULT_HYBRID_ALPHA)

    resolved_max_ctx = max_context_chunks if max_context_chunks is not None else resolved_top_k
    return RAGConfig(
        top_k=resolved_top_k,
        score_threshold=resolved_threshold,
        hybrid_alpha=resolved_alpha,
        exclude_superseded=exclude_superseded,
        max_context_chunks=resolved_max_ctx,
    )


def validate_retrieval_relevance(
    results: Sequence[RetrievalResult],
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    exclude_superseded: bool = True,
    enforce_score_on_items: bool = True,
) -> list[RetrievalResult]:
    """Filter retrieved results by relevance threshold and active-policy status."""
    valid: list[RetrievalResult] = []
    for item in results:
        if exclude_superseded and item.metadata.get("is_superseded", False):
            continue
        if enforce_score_on_items and float(item.score) < score_threshold:
            continue
        if float(item.score) <= 0.0:
            continue
        valid.append(item)
    return valid


def extract_source_references(results: Sequence[RetrievalResult]) -> list[SourceReference]:
    """Build verified `SourceReference` objects exclusively from retrieved metadata."""
    sources: list[SourceReference] = []
    for idx, item in enumerate(results, start=1):
        meta = item.metadata
        raw_pages = meta.get("page_numbers") or []
        page_numbers = [int(p) for p in raw_pages if p is not None]
        raw_page = meta.get("page_number")
        page_number = int(raw_page) if raw_page is not None else (page_numbers[0] if page_numbers else None)

        sources.append(
            SourceReference(
                chapter=meta.get("chapter"),
                section=meta.get("section"),
                section_id=meta.get("section_id"),
                page_number=page_number,
                page_numbers=page_numbers,
                filename=meta.get("filename"),
                chunk_id=item.chunk.chunk_id,
                score=round(float(item.score), 4),
                rank=idx,
            )
        )
    return sources


def _retrieve_relevant_chunks(
    question: str,
    retriever: HandbookRetriever,
    config: RAGConfig,
) -> list[RetrievalResult]:
    """Retrieve relevant chunks via Day 2 retriever with two-part clause support."""
    primary_results = retrieve(
        question,
        retriever=retriever,
        top_k=config.top_k,
        score_threshold=config.score_threshold,
        exclude_superseded=config.exclude_superseded,
        hybrid_alpha=config.hybrid_alpha,
    )
    if not primary_results:
        return []

    # In hybrid mode, `retrieve()` has already gated dense cosine similarity by `score_threshold`.
    # We still validate active-policy status and positive combined score.
    validated = validate_retrieval_relevance(
        primary_results,
        score_threshold=config.score_threshold,
        exclude_superseded=config.exclude_superseded,
        enforce_score_on_items=(config.hybrid_alpha is None),
    )
    if not validated:
        return []

    # For two-part questions joined by " and " where both clauses are substantial,
    # ensure the first chunk aligns with the first clause (contract) and both sections appear in context.
    parts = re.split(r"\s+and\s+", question.strip(), maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2 and len(parts[0].split()) >= 5 and len(parts[1].split()) >= 5:
        clause_threshold = config.score_threshold * 0.85
        first_hits = retrieve(
            parts[0],
            retriever=retriever,
            top_k=1,
            score_threshold=clause_threshold,
            exclude_superseded=config.exclude_superseded,
            hybrid_alpha=config.hybrid_alpha,
        )
        second_hits = retrieve(
            parts[1],
            retriever=retriever,
            top_k=1,
            score_threshold=clause_threshold,
            exclude_superseded=config.exclude_superseded,
            hybrid_alpha=config.hybrid_alpha,
        )
        ordered: list[RetrievalResult] = []
        seen_ids: set[str] = set()
        for candidate in list(first_hits) + list(second_hits) + validated:
            cid = candidate.chunk.chunk_id
            if cid not in seen_ids:
                seen_ids.add(cid)
                ordered.append(candidate)
            if len(ordered) >= config.max_context_chunks:
                break
        return ordered

    return validated[: config.max_context_chunks]


class RAGPipeline:
    """Modular Day 3 RAG pipeline connecting retrieval, grounding, and Ollama generation."""

    def __init__(
        self,
        retriever: HandbookRetriever,
        llm_service: OllamaLLMService | None = None,
        rag_config: RAGConfig | None = None,
        llm_config: LLMConfig | None = None,
        chat_fn: Callable[..., str] | None = None,
    ) -> None:
        self.retriever = retriever
        self.rag_config = rag_config or get_rag_config()
        if llm_service is not None:
            self.llm_service = llm_service
        else:
            resolved_llm_cfg = llm_config or get_llm_config()
            self.llm_service = OllamaLLMService(config=resolved_llm_cfg, chat_fn=chat_fn)

    @classmethod
    def from_handbook(
        cls,
        handbook_path: str | Path,
        rag_config: RAGConfig | None = None,
        llm_config: LLMConfig | None = None,
        chat_fn: Callable[..., str] | None = None,
    ) -> "RAGPipeline":
        """Build a `RAGPipeline` directly from a Markdown or PDF handbook file."""
        retriever = build_retrieval_index(handbook_path)
        return cls(
            retriever=retriever,
            rag_config=rag_config,
            llm_config=llm_config,
            chat_fn=chat_fn,
        )

    def ask(self, question: str, raise_on_error: bool = False) -> RAGResponse:
        """Answer an employee question using Day 2 retrieval + grounded LLM generation."""
        if not isinstance(question, str):
            if raise_on_error:
                raise TypeError(f"Question must be a string, got {type(question).__name__}")
            return RAGResponse(
                answer="Invalid question format. Please enter a text question.",
                section=None,
                sources=[],
                status="empty_question",
                error=f"Question must be a string, got {type(question).__name__}",
                error_type="invalid_input",
                model=self.llm_service.config.model,
            )

        cleaned = " ".join(question.split()).strip()
        if not cleaned:
            if raise_on_error:
                raise ValueError("Question cannot be empty.")
            return RAGResponse(
                answer="Question cannot be empty. Please enter a valid HR question.",
                section=None,
                sources=[],
                status="empty_question",
                error="Question cannot be empty.",
                error_type="invalid_input",
                model=self.llm_service.config.model,
            )

        if is_prompt_injection_only(cleaned):
            return RAGResponse(
                answer=REFUSAL_TEXT,
                section=None,
                sources=[],
                status="insufficient_context",
                model=self.llm_service.config.model,
                retrieved_count=0,
            )

        relevant_results = _retrieve_relevant_chunks(cleaned, self.retriever, self.rag_config)
        if not relevant_results:
            return RAGResponse(
                answer=REFUSAL_TEXT,
                section=None,
                sources=[],
                status="insufficient_context",
                model=self.llm_service.config.model,
                retrieved_count=0,
            )

        sources = extract_source_references(relevant_results)
        model_name = self.llm_service.config.model

        try:
            generated = self.llm_service.generate_answer(cleaned, relevant_results)
        except LLMTimeoutError as exc:
            if raise_on_error:
                raise
            return RAGResponse(
                answer=(
                    f"LLM service error (timeout): The model '{model_name}' timed out "
                    "while generating an answer. Please try again."
                ),
                section=None,
                sources=sources,
                status="service_error",
                error=str(exc),
                error_type="timeout",
                model=model_name,
                retrieved_count=len(relevant_results),
            )
        except LLMUnavailableError as exc:
            if raise_on_error:
                raise
            return RAGResponse(
                answer=(
                    f"LLM service error (unavailable): Could not reach the LLM service "
                    f"or model '{model_name}'. Ensure Ollama is running and the model is pulled."
                ),
                section=None,
                sources=sources,
                status="service_error",
                error=str(exc),
                error_type="unavailable",
                model=model_name,
                retrieved_count=len(relevant_results),
            )
        except LLMResponseError as exc:
            if raise_on_error:
                raise
            return RAGResponse(
                answer=(
                    "LLM service error (malformed response): The model returned an invalid "
                    "or empty response. Please try again."
                ),
                section=None,
                sources=sources,
                status="service_error",
                error=str(exc),
                error_type="malformed_response",
                model=model_name,
                retrieved_count=len(relevant_results),
            )
        except LLMServiceError as exc:
            if raise_on_error:
                raise
            return RAGResponse(
                answer=f"LLM service error: {exc}",
                section=None,
                sources=sources,
                status="service_error",
                error=str(exc),
                error_type="service_error",
                model=model_name,
                retrieved_count=len(relevant_results),
            )

        if generated == REFUSAL_TEXT:
            return RAGResponse(
                answer=REFUSAL_TEXT,
                section=None,
                sources=[],
                status="insufficient_context",
                model=model_name,
                retrieved_count=len(relevant_results),
            )

        primary_section = sources[0].section if sources else None
        return RAGResponse(
            answer=generated,
            section=primary_section,
            sources=sources,
            status="answered",
            model=model_name,
            retrieved_count=len(relevant_results),
        )


def answer_question(
    question: str,
    retriever: HandbookRetriever,
    llm_service: OllamaLLMService | None = None,
    rag_config: RAGConfig | None = None,
    chat_fn: Callable[..., str] | None = None,
    raise_on_error: bool = False,
) -> RAGResponse:
    """Convenience function to run one question through the Day 3 RAG pipeline."""
    pipeline = RAGPipeline(
        retriever=retriever,
        llm_service=llm_service,
        rag_config=rag_config,
        chat_fn=chat_fn,
    )
    return pipeline.ask(question, raise_on_error=raise_on_error)
