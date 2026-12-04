"""Text chunking utilities for HR handbook documents.

Provides three chunking strategies so they can be benchmarked and reused:
1. Fixed-size overlapping word chunks (baseline).
2. Pure section-level chunks (one chunk per section).
3. Section-aware overlapping chunks (recommended): preserves section boundaries
   while splitting oversized sections with configurable word overlap and attaching
   rich metadata (filename, chapter, section, section_id, page_number) to every chunk.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .document_loader import DocumentSection


@dataclass
class DocumentChunk:
    """A retrievable text chunk paired with structured source metadata."""

    chunk_id: str
    text: str
    raw_text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentChunk":
        return cls(
            chunk_id=data["chunk_id"],
            text=data["text"],
            raw_text=data["raw_text"],
            metadata=dict(data["metadata"]),
        )


def _split_words_with_overlap(
    words: list[str],
    max_words: int,
    overlap_words: int,
) -> list[list[str]]:
    """Split a list of words into overlapping slices."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and < max_words")

    if len(words) <= max_words:
        return [words]

    step = max_words - overlap_words
    windows: list[list[str]] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        windows.append(words[start:end])
        if end == len(words):
            break
        start += step
    return windows


def _word_to_page_map(section: DocumentSection) -> list[int | None]:
    """Map each word index in `section.text` to its originating page number."""
    word_pages: list[int | None] = []
    if section.line_pages:
        for line, page_num in section.line_pages:
            line_words = line.split()
            word_pages.extend([page_num] * len(line_words))
    if not word_pages:
        word_pages = [section.page_number] * len(section.text.split())
    return word_pages


def _format_chunk_text(chapter: str, section: str, body: str) -> str:
    """Include structural heading context in the embedded chunk text."""
    if chapter and section and chapter != section:
        return f"Chapter: {chapter}\nSection: {section}\n\n{body}"
    if section:
        return f"Section: {section}\n\n{body}"
    return body


def chunk_by_fixed_size(
    text: str,
    chunk_size: int = 120,
    overlap: int = 30,
    filename: str = "handbook",
) -> list[DocumentChunk]:
    """Split raw text into fixed-size word chunks with overlap (baseline strategy)."""
    if not text.strip():
        return []
    words = text.split()
    windows = _split_words_with_overlap(words, max_words=chunk_size, overlap_words=overlap)
    chunks: list[DocumentChunk] = []
    for idx, window in enumerate(windows):
        body = " ".join(window)
        chunks.append(
            DocumentChunk(
                chunk_id=f"fixed_{idx}",
                text=body,
                raw_text=body,
                metadata={
                    "filename": filename,
                    "chapter": None,
                    "section": None,
                    "section_id": None,
                    "page_number": None,
                    "page_numbers": [],
                    "chunk_index": idx,
                    "word_count": len(window),
                    "is_superseded": False,
                },
            )
        )
    return chunks


def chunk_by_section(
    sections: list[DocumentSection],
    include_superseded: bool = True,
) -> list[DocumentChunk]:
    """Create exactly one chunk per DocumentSection without splitting."""
    chunks: list[DocumentChunk] = []
    for idx, sec in enumerate(sections):
        if not include_superseded and sec.is_superseded:
            continue
        body = sec.text.strip()
        if not body:
            continue
        sec_key = sec.section_id or f"sec_{idx}"
        chunks.append(
            DocumentChunk(
                chunk_id=f"{sec_key}_0",
                text=_format_chunk_text(sec.chapter, sec.section, body),
                raw_text=body,
                metadata={
                    "filename": sec.filename,
                    "chapter": sec.chapter,
                    "section": sec.section,
                    "section_id": sec.section_id,
                    "page_number": sec.page_number,
                    "page_numbers": list(sec.page_numbers),
                    "chunk_index": 0,
                    "word_count": len(body.split()),
                    "is_superseded": sec.is_superseded,
                },
            )
        )
    return chunks


def chunk_sections(
    sections: list[DocumentSection],
    max_words: int = 180,
    overlap_words: int = 40,
    include_superseded: bool = True,
) -> list[DocumentChunk]:
    """Split structured handbook sections into size-bounded overlapping chunks.

    - Sections whose body is <= `max_words` stay intact as a single coherent chunk.
    - Larger sections are split with `overlap_words` overlap so boundary facts are
      not lost, while keeping `filename`, `chapter`, `section`, `section_id`, and
      `page_number` metadata on every resulting chunk.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and < max_words")

    chunks: list[DocumentChunk] = []
    for sec_idx, sec in enumerate(sections):
        if not include_superseded and sec.is_superseded:
            continue
        body = sec.text.strip()
        if not body:
            continue

        words = body.split()
        sec_key = sec.section_id or f"sec_{sec_idx}"

        if len(words) <= max_words:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{sec_key}_0",
                    text=_format_chunk_text(sec.chapter, sec.section, body),
                    raw_text=body,
                    metadata={
                        "filename": sec.filename,
                        "chapter": sec.chapter,
                        "section": sec.section,
                        "section_id": sec.section_id,
                        "page_number": sec.page_number,
                        "page_numbers": list(sec.page_numbers),
                        "chunk_index": 0,
                        "word_count": len(words),
                        "is_superseded": sec.is_superseded,
                    },
                )
            )
            continue

        # Split oversized sections with overlapping windows and map each window's pages
        word_pages = _word_to_page_map(sec)
        step = max_words - overlap_words
        start = 0
        sub_idx = 0
        while start < len(words):
            end = min(start + max_words, len(words))
            sub_words = words[start:end]
            sub_body = " ".join(sub_words)
            sub_pages = sorted({p for p in word_pages[start:end] if p is not None})
            first_page = sub_pages[0] if sub_pages else sec.page_number

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{sec_key}_{sub_idx}",
                    text=_format_chunk_text(sec.chapter, sec.section, sub_body),
                    raw_text=sub_body,
                    metadata={
                        "filename": sec.filename,
                        "chapter": sec.chapter,
                        "section": sec.section,
                        "section_id": sec.section_id,
                        "page_number": first_page,
                        "page_numbers": sub_pages if sub_pages else list(sec.page_numbers),
                        "chunk_index": sub_idx,
                        "word_count": len(sub_words),
                        "is_superseded": sec.is_superseded,
                    },
                )
            )
            if end == len(words):
                break
            start += step
            sub_idx += 1

    return chunks
