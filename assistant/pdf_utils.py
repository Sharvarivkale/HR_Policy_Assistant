"""Helper utilities for rendering Markdown HR handbooks into multi-page PDFs.

Useful for testing and demonstrating the PyPDF ingestion pipeline against
synthetic or starter Markdown handbooks without modifying `data/handbook.md`.
"""
from __future__ import annotations

from pathlib import Path
from fpdf import FPDF


def _to_latin1_safe(text: str) -> str:
    """Replace Unicode symbols (such as ₹ and em-dashes) for core PDF fonts."""
    replacements = {
        "₹": "INR ",
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "…": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def markdown_to_pdf(markdown_path: str | Path, output_pdf_path: str | Path) -> Path:
    """Convert a Markdown HR handbook into a clean multi-page PDF file."""
    md_path = Path(markdown_path)
    pdf_path = Path(output_pdf_path)
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_margins(15, 15, 15)

    for raw_line in md_path.read_text(encoding="utf-8").splitlines():
        line = _to_latin1_safe(raw_line.strip())
        if not line:
            pdf.ln(3)
            continue

        pdf.set_x(pdf.l_margin)
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(pdf.epw, 8, line[2:].strip())
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(pdf.epw, 7, line[3:].strip())
            pdf.ln(1)
        elif line.startswith("### "):
            pdf.ln(1)
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(pdf.epw, 6, line[4:].strip())
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(pdf.epw, 5, line)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(pdf_path))
    return pdf_path
