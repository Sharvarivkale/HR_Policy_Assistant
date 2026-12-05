"""Your HR assistant: answers questions from the handbook only, with the section it used.

Preserves the mandatory starter-pack contract (`handbook_path`, `load_handbook`,
`answer`) while powering retrieval through the Day 2 document-processing,
Sentence-Transformer embedding, and FAISS vector-search pipeline and Day 3
Ollama / OpenAI-compatible RAG answer generation (`assistant.rag` & `assistant.llm`).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import re
from typing import Any

from .document_loader import extract_text_from_pdf
from .llm import LLMServiceUnavailableError
from .rag import (
    REFUSAL_ANSWER,
    RAGResponse,
    answer_with_rag,
    retrieve_relevant_chunks,
)
from .retriever import (
    HandbookRetriever,
    build_retrieval_index,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "get", "have", "how", "i", "if", "in", "is", "it", "many",
    "may", "me", "much", "my", "of", "on", "or", "per", "please", "should",
    "tell", "that", "the", "their", "them", "there", "this", "to", "up", "what",
    "when", "where", "which", "who", "will", "with", "you", "your",
}

_SYNONYMS: dict[str, set[str]] = {
    "wfh": {"home", "remote", "hybrid"},
    "home": {"wfh", "remote", "hybrid"},
    "leave": {"leaves", "off", "holiday", "holidays"},
    "leaves": {"leave", "off"},
    "salary": {"pay", "ctc", "payroll", "allowance"},
    "money": {"allowance", "bonus", "reimbursement", "limit", "rupees"},
    "memory": {"ram", "gb"},
    "ram": {"memory", "gb"},
    "engineer": {"engineers", "software", "data"},
    "engineers": {"engineer", "software", "data"},
    "parent": {"parents", "father", "mother", "family"},
    "parents": {"parent", "father", "mother"},
    "dies": {"death", "bereavement", "passes"},
    "passes": {"dies", "death", "bereavement"},
    "stolen": {"theft", "lost"},
    "computer": {"laptop"},
    "dinner": {"meal", "meals", "client"},
    "hotel": {"stay", "night", "limit"},
    "recommended": {"refer", "referral", "referred"},
    "reward": {"bonus"},
    "f&f": {"settlement", "final"},
}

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


def _tokenize_content(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    expanded: set[str] = set()
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        expanded.add(tok)
        if tok in _SYNONYMS:
            expanded.update(_SYNONYMS[tok])
    return expanded


def _parse_markdown_tables_and_sentences(text: str) -> tuple[list[str], list[str]]:
    """Separate Markdown table rows (formatted cleanly) and prose sentences."""
    table_entries: list[str] = []
    prose_lines: list[str] = []
    headers: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells):
                continue
            if not headers:
                headers = cells
            else:
                pairs = [
                    f"{h}: {val}" if h else val
                    for h, val in zip(headers, cells)
                    if val
                ]
                if pairs:
                    table_entries.append("; ".join(pairs) + ".")
        else:
            headers = []
            if stripped:
                prose_lines.append(stripped)

    prose = " ".join(prose_lines)
    # Split prose into sentences without breaking decimals like 1.75 or section refs like 4.2
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9₹])", prose)
    sentences = [s.strip() for s in sentences if s.strip()]
    return table_entries, sentences


def _extract_concise_answer(
    question: str,
    chunk_text: str,
    secondary_text: str | None = None,
    max_chars: int = 750,
) -> str:
    """Deterministic Day 2 extractive fallback used only when no LLM endpoint is configured/running."""
    q_tokens = _tokenize_content(question)
    table_entries, sentences = _parse_markdown_tables_and_sentences(chunk_text)
    candidates = table_entries + sentences

    if not candidates:
        return chunk_text.strip()[:max_chars]

    scored: list[tuple[float, int, str]] = []
    for idx, cand in enumerate(candidates):
        cand_lower = cand.lower()
        cand_tokens = set(re.findall(r"[a-z0-9]+", cand_lower))
        overlap = len(q_tokens & cand_tokens)
        has_fact = 0.5 if re.search(r"(\d|₹|inr|%|week|month|day|hour|gb)", cand_lower) else 0.0
        example_penalty = -0.75 if cand_lower.startswith("example:") else 0.0
        pos_bonus = 0.15 if idx < 2 else 0.0
        score = overlap + has_fact + example_penalty + pos_bonus
        scored.append((score, idx, cand))

    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)

    chosen: list[str] = []
    chosen_indices: set[int] = set()
    total_len = 0
    for _, idx, cand in scored[:3]:
        if len(chosen) >= 2 and total_len + len(cand) + 1 > max_chars:
            break
        if total_len + len(cand) + 1 > max_chars:
            continue
        chosen.append(cand)
        chosen_indices.add(idx)
        total_len += len(cand) + 1
        if len(chosen) == 2:
            break

    ordered = [candidates[i] for i in sorted(chosen_indices)]
    answer_text = " ".join(ordered).strip()

    if secondary_text and len(answer_text) < max_chars - 120:
        sec_tables, sec_sents = _parse_markdown_tables_and_sentences(secondary_text)
        sec_cands = sec_tables + sec_sents
        if sec_cands:
            best_sec = max(
                sec_cands,
                key=lambda s: len(q_tokens & set(re.findall(r"[a-z0-9]+", s.lower()))),
            )
            if best_sec not in answer_text and len(answer_text) + len(best_sec) + 1 <= max_chars:
                answer_text = f"{answer_text} {best_sec}".strip()

    if len(answer_text) > max_chars:
        answer_text = answer_text[: max_chars - 3].rstrip() + "..."
    return answer_text


def _has_explicit_llm_config() -> bool:
    """Return True if an LLM endpoint or strict LLM mode is explicitly configured."""
    return bool(
        os.environ.get("LLM_BASE_URL", "").strip()
        or os.environ.get("OLLAMA_BASE_URL", "").strip()
        or os.environ.get("LLM_MODEL", "").strip()
        or os.environ.get("OLLAMA_MODEL", "").strip()
        or os.environ.get("LLM_API_KEY", "").strip()
        or os.environ.get("RAG_REQUIRE_LLM", "").strip().lower() in {"1", "true", "yes"}
    )


def _extractive_fallback(question: str, retriever: HandbookRetriever) -> dict[str, Any]:
    """Run Day 2 grounded extractive answer selection when optional local Ollama is absent."""
    results = retrieve_relevant_chunks(question, retriever=retriever)
    if not results:
        return {"answer": REFUSAL_ANSWER, "section": None}

    top = results[0]
    secondary_text = None
    if len(results) > 1 and results[1].metadata.get("section") != top.metadata.get("section"):
        secondary_text = results[1].text

    concise = _extract_concise_answer(question, top.text, secondary_text=secondary_text)
    if not concise:
        return {"answer": REFUSAL_ANSWER, "section": None}
    return {"answer": concise, "section": top.metadata.get("section")}


def answer_with_sources(question: str) -> RAGResponse:
    """Run the full Day 3 RAG pipeline and return answer plus verified source metadata."""
    if question is None or (isinstance(question, str) and not question.strip()):
        return RAGResponse(
            answer=REFUSAL_ANSWER,
            section=None,
            sources=[],
            is_fallback=True,
            model=None,
            retrieved_count=0,
        )
    retriever = _get_retriever()
    return answer_with_rag(question, retriever=retriever)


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
    if question is None or (isinstance(question, str) and not question.strip()):
        return {"answer": REFUSAL_ANSWER, "section": None}

    retriever = _get_retriever()
    try:
        rag_response = answer_with_rag(question, retriever=retriever)
        return rag_response.to_starter_dict()
    except LLMServiceUnavailableError:
        allow_fallback = os.environ.get("RAG_ALLOW_EXTRACTIVE_FALLBACK", "1").strip().lower() not in {
            "0",
            "false",
            "no",
        }
        if _has_explicit_llm_config() or not allow_fallback:
            raise
        logger.warning(
            "Local Ollama endpoint is not reachable and no LLM_* environment variables are set; "
            "using Day 2 extractive retrieval fallback."
        )
        return _extractive_fallback(question, retriever)
