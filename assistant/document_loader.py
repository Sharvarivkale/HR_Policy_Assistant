"""Document loading and structured text extraction for HR handbooks (PDF & Markdown).

Extracts text from PDF files using PyPDF (`pypdf`) while preserving page numbers,
and also supports Markdown/text handbooks (such as the starter `data/handbook.md`)
so the same pipeline works seamlessly across formats. Identifies chapter headings,
section numbers/titles, and superseded policy sections (Appendix A).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Iterable

from pypdf import PdfReader
from pypdf.errors import PdfReadError


# Matches Markdown headings: "## 4. Kinds of leave" or "### 4.2 Earned leave"
_MD_CHAPTER_RE = re.compile(r"^##\s+(?!#)(.+?)\s*$")
_MD_SECTION_RE = re.compile(r"^###\s+(?!#)(.+?)\s*$")

# Matches plain-text / PDF headings without Markdown hashes:
# e.g. "4. Kinds of leave", "Chapter 4: Kinds of leave", "Appendix A: Superseded policies"
_PDF_CHAPTER_RE = re.compile(
    r"^(?:Chapter\s+)?(\d{1,2})\.\s+([A-Z][A-Za-z0-9 ,:&'()\-/]{2,90})$"
)
_PDF_APPENDIX_RE = re.compile(
    r"^(Appendix\s+[A-Z](?:\s*[:.\-]\s*|\s+).+?)\s*$"
)
# Matches section headings such as "4.2 Earned leave" or "A.1 Work from home policy 2023 (superseded by 5.1)"
_SECTION_ID_TITLE_RE = re.compile(
    r"^([A-Z]\.\d+|\d{1,2}\.\d{1,2})\s+([A-Z][^\n]{1,140})$"
)
_SECTION_ID_ONLY_RE = re.compile(r"^([A-Z]\.\d+|\d{1,2}\.\d{1,2})\b")

# Common TOC line pattern in Markdown or PDF: "- 1. Introduction" or "1. Introduction .... 3"
_TOC_BULLET_RE = re.compile(r"^\s*[-*]\s+(\d{1,2}\.|Appendix\s+[A-Z])", re.IGNORECASE)


@dataclass(frozen=True)
class PageContent:
    """Raw extracted text for a single page (or full text document)."""

    text: str
    filename: str
    page_number: int | None = None


@dataclass
class DocumentSection:
    """A logical policy section parsed from the handbook with full hierarchy metadata."""

    section_id: str | None
    section: str
    chapter: str
    text: str
    filename: str
    page_number: int | None = None
    page_numbers: list[int] = field(default_factory=list)
    is_superseded: bool = False
    line_pages: list[tuple[str, int | None]] = field(default_factory=list)


def _clean_extracted_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines in extracted text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove trailing spaces per line while preserving paragraph breaks
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_pdf_pages(file_path: str | Path) -> list[PageContent]:
    """Read a PDF file using PyPDF and return one PageContent per page.

    Args:
        file_path: Path to a `.pdf` HR handbook file.

    Returns:
        List of `PageContent` objects with 1-based `page_number`.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is not a PDF, is empty, encrypted, or unreadable.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF handbook not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got directory/other: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise ValueError(f"Failed to parse PDF '{path.name}': {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Unable to open PDF '{path.name}': {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise ValueError(f"PDF '{path.name}' is password-protected and cannot be read.")
        except Exception as exc:
            raise ValueError(f"PDF '{path.name}' is encrypted: {exc}") from exc

    pages: list[PageContent] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_extracted_text(raw_text)
        pages.append(
            PageContent(
                text=cleaned,
                filename=path.name,
                page_number=idx,
            )
        )

    if not any(p.text for p in pages):
        raise ValueError(
            f"No extractable text found in PDF '{path.name}'. "
            "If this is a scanned PDF, OCR is required before indexing."
        )
    return pages


def load_markdown_document(file_path: str | Path) -> list[PageContent]:
    """Load a Markdown or plain-text HR handbook as a single PageContent."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Handbook file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got directory/other: {path}")

    text = path.read_text(encoding="utf-8")
    cleaned = _clean_extracted_text(text)
    if not cleaned:
        raise ValueError(f"Handbook file '{path.name}' is empty.")
    return [PageContent(text=cleaned, filename=path.name, page_number=None)]


def load_document(file_path: str | Path) -> list[PageContent]:
    """Load an HR handbook from `.pdf`, `.md`, or `.txt` into PageContent objects."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf_pages(path)
    if suffix in {".md", ".markdown", ".txt"}:
        return load_markdown_document(path)
    raise ValueError(
        f"Unsupported handbook format '{path.suffix}' for '{path.name}'. "
        "Supported formats: .pdf, .md, .txt"
    )


def extract_text_from_pdf(file_path: str | Path) -> str:
    """Extract concatenated text from all pages of a PDF with page markers."""
    pages = load_pdf_pages(file_path)
    parts = []
    for page in pages:
        if page.text:
            parts.append(page.text)
    return "\n\n".join(parts)


def _is_superseded_heading(chapter: str, section: str) -> bool:
    """Return True when a heading belongs to superseded policies (Appendix A)."""
    combined = f"{chapter} {section}".lower()
    return (
        "appendix a" in combined
        or "superseded" in combined
        or bool(re.match(r"^A\.\d+\b", section.strip()))
    )


def _looks_like_toc_line(line: str) -> bool:
    stripped = line.strip()
    if _TOC_BULLET_RE.match(stripped):
        return True
    # Dotted leader lines like "1. Introduction ........ 2"
    if re.search(r"\.{3,}\s*\d+$", stripped):
        return True
    return False


def _detect_heading(
    line: str,
    in_contents: bool,
) -> tuple[str | None, str | None, bool]:
    """Classify a line as ('chapter', title, in_contents) or ('section', title, in_contents).

    Returns:
        (heading_kind, heading_title, updated_in_contents)
    """
    stripped = line.strip()
    if not stripped:
        return None, None, in_contents

    # 1. Explicit Markdown headings
    md_chap = _MD_CHAPTER_RE.match(stripped)
    if md_chap:
        title = md_chap.group(1).strip()
        if title.lower() in {"contents", "table of contents"}:
            return None, None, True
        return "chapter", title, False

    md_sec = _MD_SECTION_RE.match(stripped)
    if md_sec:
        return "section", md_sec.group(1).strip(), False

    # Skip table-of-contents bullet/leader entries before real chapters start
    if in_contents and _looks_like_toc_line(stripped):
        return None, None, True

    # 2. Plain-text / PDF headings (no Markdown hashes)
    if stripped.lower() in {"contents", "table of contents"}:
        return None, None, True

    app_match = _PDF_APPENDIX_RE.match(stripped)
    if app_match and not stripped.endswith("."):
        return "chapter", app_match.group(1).strip(), False

    sec_match = _SECTION_ID_TITLE_RE.match(stripped)
    if sec_match and not stripped.endswith("."):
        return "section", stripped, False

    chap_match = _PDF_CHAPTER_RE.match(stripped)
    if chap_match and not stripped.endswith("."):
        num = int(chap_match.group(1))
        if 1 <= num <= 50:
            return "chapter", f"{num}. {chap_match.group(2).strip()}", False

    return None, None, in_contents


def extract_structured_sections(
    pages: Iterable[PageContent],
    filename: str | None = None,
) -> list[DocumentSection]:
    """Parse extracted pages into structured `DocumentSection` objects.

    Preserves chapter title, section title/number, filename, and exact page
    number(s) for each section, while skipping the Table of Contents block.
    """
    pages_list = list(pages)
    if not pages_list:
        return []

    resolved_filename = filename or pages_list[0].filename
    sections: list[DocumentSection] = []

    current_chapter = "General"
    current_section_title = "Introduction"
    current_section_id: str | None = None
    current_lines: list[tuple[str, int | None]] = []
    in_contents = False
    seen_real_heading = False

    def flush_section() -> None:
        nonlocal current_lines
        body = "\n".join(line for line, _ in current_lines).strip()
        if body:
            is_bare_chapter_intro = (
                current_section_id is not None
                and "." not in current_section_id
                and not current_section_id.startswith("Appendix")
                and len(body.split()) < 40
                and "|" not in body
                and not re.search(r"\d", body)
            )
            if not is_bare_chapter_intro:
                page_nums = sorted({p for _, p in current_lines if p is not None})
                first_page = page_nums[0] if page_nums else None
                sections.append(
                    DocumentSection(
                        section_id=current_section_id,
                        section=current_section_title,
                        chapter=current_chapter,
                        text=body,
                        filename=resolved_filename,
                        page_number=first_page,
                        page_numbers=page_nums,
                        is_superseded=_is_superseded_heading(current_chapter, current_section_title),
                        line_pages=list(current_lines),
                    )
                )
        current_lines = []

    for page in pages_list:
        for raw_line in page.text.split("\n"):
            stripped = raw_line.strip()
            # Ignore single-line PDF page footers such as "Page 3 of 28" or bare page numbers
            if page.page_number is not None and re.match(
                r"^(?:page\s+)?\d+(?:\s+of\s+\d+)?$", stripped, re.IGNORECASE
            ):
                continue

            kind, title, new_in_contents = _detect_heading(raw_line, in_contents)
            in_contents = new_in_contents

            if kind == "chapter" and title is not None:
                flush_section()
                seen_real_heading = True
                current_chapter = title
                current_section_title = title
                chap_id_match = re.match(r"^(\d+|Appendix\s+[A-Z])\b", title)
                current_section_id = chap_id_match.group(1) if chap_id_match else None
                continue

            if kind == "section" and title is not None:
                flush_section()
                seen_real_heading = True
                current_section_title = title
                sec_id_match = _SECTION_ID_ONLY_RE.match(title)
                current_section_id = sec_id_match.group(1) if sec_id_match else None
                continue

            if in_contents and not seen_real_heading:
                continue

            # Ignore standalone document H1 title before first chapter if empty/short header
            if not seen_real_heading and stripped.startswith("# "):
                current_chapter = stripped.lstrip("# ").strip()
                current_section_title = current_chapter
                continue

            current_lines.append((raw_line, page.page_number))

    flush_section()

    # Fallback: if a document has no recognizable chapter/section headings at all,
    # return one section per page so generic PDFs/documents still index cleanly.
    if not sections:
        for page in pages_list:
            if page.text.strip():
                sections.append(
                    DocumentSection(
                        section_id=None,
                        section=f"Page {page.page_number}" if page.page_number else resolved_filename,
                        chapter=resolved_filename,
                        text=page.text.strip(),
                        filename=resolved_filename,
                        page_number=page.page_number,
                        page_numbers=[page.page_number] if page.page_number else [],
                        is_superseded=False,
                        line_pages=[(ln, page.page_number) for ln in page.text.splitlines()],
                    )
                )

    return sections
