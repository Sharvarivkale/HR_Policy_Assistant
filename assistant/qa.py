"""Your HR assistant: answers questions from the handbook only, with the section it used.

Preserves the mandatory starter-pack contract (`handbook_path`, `load_handbook`,
`answer`) while powering retrieval through the Day 2 document-processing,
Sentence-Transformer embedding, and FAISS vector-search pipeline and grounded
answer synthesis through the Day 3 Ollama RAG pipeline (`assistant.rag` +
`assistant.llm`).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .document_loader import extract_text_from_pdf
from .rag import RAGPipeline, RAGResponse
from .retriever import HandbookRetriever, build_retrieval_index

ROOT = Path(__file__).resolve().parents[1]

# Cache index by (resolved_path, mtime_ns) so HANDBOOK_PATH overrides in tests reload safely.
_RETRIEVER_CACHE: dict[tuple[str, int], HandbookRetriever] = {}


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """Load the handbook text (supports Markdown/text and PDF via PyPDF)."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run  python data/generate.py --me <your email>  first"
        )
    if path.suffix.lower() == ".pdf":
        return extract_text_from_pdf(path)
    return path.read_text(encoding="utf-8")


def _get_retriever() -> HandbookRetriever:
    """Return a cached `HandbookRetriever` for the current `handbook_path()`."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run  python data/generate.py --me <your email>  first"
        )
    stat = path.stat()
    cache_key = (str(path.resolve()), stat.st_mtime_ns)
    if cache_key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE.clear()
        _RETRIEVER_CACHE[cache_key] = build_retrieval_index(path)
    return _RETRIEVER_CACHE[cache_key]


def answer_with_rag(question: str) -> RAGResponse:
    """Run the full Day 3 RAG pipeline and return structured answer + source metadata."""
    retriever = _get_retriever()
    pipeline = RAGPipeline(retriever=retriever)
    return pipeline.ask(question, raise_on_error=False)


def answer(question: str) -> dict[str, Any]:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    response = answer_with_rag(question)
    return {"answer": response.answer, "section": response.section}
