"""Complete Day 3 Retrieval-Augmented Generation (RAG) pipeline for HR policy QA.

Combines:
1. Question validation & empty/injection guards
2. Day 2 semantic/hybrid FAISS retrieval (`assistant.retriever`)
3. Configurable similarity threshold validation
4. Metadata-rich context preparation (`chapter`, `section`, `page_number`)
5. Grounded Ollama / OpenAI-compatible LLM generation (`assistant.llm`)
6. Verified source-reference extraction strictly from retrieved chunk metadata
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any, Sequence

from .llm import LLMConfig, OllamaLLMService
from .retriever import DEFAULT_SCORE_THRESHOLD, HandbookRetriever, retrieve
from .vector_store import RetrievalResult


REFUSAL_ANSWER = "Please ask HR"
DEFAULT_TOP_K = 3
DEFAULT_HYBRID_ALPHA = 0.75
DEFAULT_MAX_ANSWER_CHARS = 800

_PURE_REFUSAL_RE = re.compile(
    r"^(?:"
    r"please\s+ask\s+hr\.?"
    r"|(?:sorry,?\s*)?(?:the\s+)?(?:provided\s+|supplied\s+)?"
    r"(?:handbook|context|text|document)(?:\s+(?:handbook|context|text|document))?\s+"
    r"(?:does\s+not|doesn't|did\s+not)\s+"
    r"(?:cover|contain|mention|include|provide|specify|state)\b.*"
    r"|(?:i\s+)?(?:cannot|can't|could\s+not|am\s+unable\s+to)\s+"
    r"(?:find|answer|determine)\b.*(?:(?:provided|supplied)\s+(?:handbook|context)|please\s+ask\s+hr).*"
    r"|there\s+is\s+(?:no|insufficient)\s+(?:information|evidence|mention)\s+in\s+the\s+"
    r"(?:provided\s+|supplied\s+)?(?:handbook|context)(?:\s+(?:handbook|context))?\b.*"
    r")$",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class SourceReference:
    """Verified source citation extracted strictly from retrieved chunk metadata."""

    chapter: str | None
    section: str | None
    section_id: str | None
    page_number: int | None
    page_numbers: list[int]
    filename: str | None
    score: float
    chunk_id: str

    @classmethod
    def from_retrieval_result(cls, result: RetrievalResult) -> "SourceReference":
        meta = result.metadata or {}
        raw_pages = meta.get("page_numbers") or []
        page_numbers = [int(p) for p in raw_pages if isinstance(p, int)]
        page_num = meta.get("page_number")
        resolved_page = int(page_num) if isinstance(page_num, int) else (page_numbers[0] if page_numbers else None)
        return cls(
            chapter=meta.get("chapter"),
            section=meta.get("section"),
            section_id=meta.get("section_id"),
            page_number=resolved_page,
            page_numbers=page_numbers,
            filename=meta.get("filename"),
            score=round(float(result.score), 4),
            chunk_id=result.chunk.chunk_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chapter": self.chapter,
            "section": self.section,
            "section_id": self.section_id,
            "page_number": self.page_number,
            "page_numbers": list(self.page_numbers),
            "filename": self.filename,
            "score": self.score,
            "chunk_id": self.chunk_id,
        }


@dataclass(frozen=True)
class RAGResponse:
    """Structured output of the Day 3 RAG pipeline."""

    answer: str
    section: str | None
    sources: list[SourceReference]
    is_fallback: bool
    model: str | None
    retrieved_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "section": self.section,
            "sources": [src.to_dict() for src in self.sources],
            "is_fallback": self.is_fallback,
            "model": self.model,
            "retrieved_count": self.retrieved_count,
        }

    def to_starter_dict(self) -> dict[str, Any]:
        """Return the mandatory AZ4C starter-pack contract."""
        return {"answer": self.answer, "section": self.section}


def resolve_score_threshold(score_threshold: float | None = None) -> float:
    """Resolve and validate the retrieval similarity threshold."""
    if score_threshold is None:
        raw = os.environ.get("RAG_SCORE_THRESHOLD", "").strip()
        threshold = float(raw) if raw else DEFAULT_SCORE_THRESHOLD
    else:
        threshold = float(score_threshold)

    if not (-1.0 <= threshold <= 1.0):
        raise ValueError(f"score_threshold must be between -1.0 and 1.0, got {threshold}")
    return threshold


def resolve_top_k(top_k: int | None = None) -> int:
    """Resolve and validate top_k chunk count."""
    if top_k is None:
        raw = os.environ.get("RAG_TOP_K", "").strip()
        k = int(raw) if raw else DEFAULT_TOP_K
    else:
        k = int(top_k)

    if k <= 0:
        raise ValueError(f"top_k must be positive, got {k}")
    return k


def retrieve_relevant_chunks(
    question: str,
    retriever: HandbookRetriever,
    top_k: int | None = None,
    score_threshold: float | None = None,
    exclude_superseded: bool = True,
    hybrid_alpha: float | None = DEFAULT_HYBRID_ALPHA,
) -> list[RetrievalResult]:
    """Retrieve and merge relevant handbook chunks for single or two-part employee questions."""
    k = resolve_top_k(top_k)
    threshold = resolve_score_threshold(score_threshold)

    primary_results = retrieve(
        question,
        retriever=retriever,
        top_k=k,
        score_threshold=threshold,
        exclude_superseded=exclude_superseded,
        hybrid_alpha=hybrid_alpha,
    )
    if not primary_results:
        return []

    # Support two-part questions joined by "and" while keeping the first part's
    # section as rank 1 per the starter-pack contract.
    parts = re.split(r"\s+and\s+", question.strip(), maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2 or len(parts[0].split()) < 5 or len(parts[1].split()) < 5:
        return primary_results

    part1_hits = retrieve(
        parts[0],
        retriever=retriever,
        top_k=1,
        score_threshold=max(0.0, threshold * 0.85),
        exclude_superseded=exclude_superseded,
        hybrid_alpha=hybrid_alpha,
    )
    part2_hits = retrieve(
        parts[1],
        retriever=retriever,
        top_k=1,
        score_threshold=max(0.0, threshold * 0.85),
        exclude_superseded=exclude_superseded,
        hybrid_alpha=hybrid_alpha,
    )

    merged: list[RetrievalResult] = []
    seen_ids: set[str] = set()
    for hit in [*part1_hits, *part2_hits, *primary_results]:
        cid = hit.chunk.chunk_id
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        merged.append(
            RetrievalResult(
                chunk=hit.chunk,
                score=hit.score,
                rank=len(merged) + 1,
            )
        )
        if len(merged) >= max(k, 4):
            break

    return merged


def _strip_outer_quotes(text: str) -> str:
    cleaned = " ".join(text.split()).strip()
    if len(cleaned) >= 2 and (
        (cleaned.startswith('"') and cleaned.endswith('"'))
        or (cleaned.startswith("'") and cleaned.endswith("'"))
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def is_refusal_response(answer_text: str) -> bool:
    """Return True if the model indicated the handbook lacks sufficient evidence."""
    cleaned = _strip_outer_quotes(answer_text)
    if not cleaned:
        return True
    if cleaned.rstrip(".").strip().lower() == "please ask hr":
        return True
    if _PURE_REFUSAL_RE.match(cleaned):
        return True
    return False


def _truncate_cleanly(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    truncated = text[: max_chars - 3]
    last_period = truncated.rfind(". ")
    if last_period >= max_chars // 2:
        return truncated[: last_period + 1].strip()
    return truncated.rstrip() + "..."


def process_llm_response(
    raw_answer: str,
    retrieved_chunks: Sequence[RetrievalResult],
    model_name: str | None = None,
    max_chars: int = DEFAULT_MAX_ANSWER_CHARS,
) -> RAGResponse:
    """Validate/normalize LLM output and attach verified source references from metadata."""
    cleaned = _strip_outer_quotes(raw_answer)
    if is_refusal_response(cleaned):
        return RAGResponse(
            answer=REFUSAL_ANSWER,
            section=None,
            sources=[],
            is_fallback=True,
            model=model_name,
            retrieved_count=len(retrieved_chunks),
        )

    final_answer = _truncate_cleanly(cleaned, max_chars=max_chars)
    sources = [SourceReference.from_retrieval_result(res) for res in retrieved_chunks]
    primary_section = sources[0].section if sources else None

    return RAGResponse(
        answer=final_answer,
        section=primary_section,
        sources=sources,
        is_fallback=False,
        model=model_name,
        retrieved_count=len(retrieved_chunks),
    )


class RAGPipeline:
    """End-to-end Day 3 RAG pipeline connecting Day 2 retrieval with Ollama generation."""

    def __init__(
        self,
        retriever: HandbookRetriever,
        llm_service: OllamaLLMService | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
        hybrid_alpha: float | None = DEFAULT_HYBRID_ALPHA,
        exclude_superseded: bool = True,
        max_answer_chars: int = DEFAULT_MAX_ANSWER_CHARS,
    ) -> None:
        self.retriever = retriever
        self.llm_service = llm_service or OllamaLLMService()
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.hybrid_alpha = hybrid_alpha
        self.exclude_superseded = exclude_superseded
        self.max_answer_chars = max_answer_chars

    def answer(self, question: str) -> RAGResponse:
        """Answer an employee question using retrieval + Ollama grounded generation."""
        if question is None:
            return RAGResponse(
                answer=REFUSAL_ANSWER,
                section=None,
                sources=[],
                is_fallback=True,
                model=None,
                retrieved_count=0,
            )
        if not isinstance(question, str):
            raise TypeError(f"Question must be a string, got {type(question).__name__}")

        cleaned_question = " ".join(question.split()).strip()
        if not cleaned_question:
            return RAGResponse(
                answer=REFUSAL_ANSWER,
                section=None,
                sources=[],
                is_fallback=True,
                model=None,
                retrieved_count=0,
            )

        retrieved = retrieve_relevant_chunks(
            cleaned_question,
            retriever=self.retriever,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
            exclude_superseded=self.exclude_superseded,
            hybrid_alpha=self.hybrid_alpha,
        )
        if not retrieved:
            return RAGResponse(
                answer=REFUSAL_ANSWER,
                section=None,
                sources=[],
                is_fallback=True,
                model=None,
                retrieved_count=0,
            )

        cfg: LLMConfig = self.llm_service.resolve_config()
        raw_reply = self.llm_service.generate_answer(cleaned_question, retrieved)
        return process_llm_response(
            raw_reply,
            retrieved_chunks=retrieved,
            model_name=cfg.model,
            max_chars=self.max_answer_chars,
        )


def answer_with_rag(
    question: str,
    retriever: HandbookRetriever,
    llm_service: OllamaLLMService | None = None,
    top_k: int | None = None,
    score_threshold: float | None = None,
    hybrid_alpha: float | None = DEFAULT_HYBRID_ALPHA,
    exclude_superseded: bool = True,
) -> RAGResponse:
    """Functional entrypoint for the complete Day 3 RAG pipeline."""
    pipeline = RAGPipeline(
        retriever=retriever,
        llm_service=llm_service,
        top_k=top_k,
        score_threshold=score_threshold,
        hybrid_alpha=hybrid_alpha,
        exclude_superseded=exclude_superseded,
    )
    return pipeline.answer(question)
