"""
Document Parser — PDF and DOCX extraction for RFP intake.

Supports:
  - PDF via pdfplumber (tables, columns) + PyPDF2 fallback
  - DOCX via python-docx
  - Plain text passthrough
"""

import io
import re
from pathlib import Path
from typing import Optional


def extract_text_from_file(file_path: str | Path, file_bytes: Optional[bytes] = None) -> str:
    """
    Extract raw text from a PDF, DOCX, or TXT file.

    Args:
        file_path: Path or filename (used to detect extension)
        file_bytes: Optional raw bytes (for Streamlit UploadedFile)

    Returns:
        Extracted text string
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return _extract_pdf(file_path, file_bytes)
    elif ext in (".docx", ".doc"):
        return _extract_docx(file_path, file_bytes)
    elif ext in (".txt", ".md"):
        if file_bytes:
            return file_bytes.decode("utf-8", errors="replace")
        return path.read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: PDF, DOCX, TXT")


def _extract_pdf(file_path, file_bytes: Optional[bytes]) -> str:
    """Extract text from PDF, preferring pdfplumber for table-aware extraction."""
    try:
        import pdfplumber

        source = io.BytesIO(file_bytes) if file_bytes else file_path
        with pdfplumber.open(source) as pdf:
            pages = []
            for i, page in enumerate(pdf.pages):
                text = page.extract_text(x_tolerance=3, y_tolerance=3) or ""
                # Also extract tables as pipe-delimited text
                for table in page.extract_tables():
                    if table:
                        rows = [" | ".join(str(cell or "") for cell in row) for row in table]
                        text += "\n[TABLE]\n" + "\n".join(rows) + "\n[/TABLE]\n"
                pages.append(f"--- Page {i+1} ---\n{text}")
            return "\n\n".join(pages)

    except ImportError:
        pass

    # Fallback: PyPDF2
    try:
        import PyPDF2

        source = io.BytesIO(file_bytes) if file_bytes else open(file_path, "rb")
        reader = PyPDF2.PdfReader(source)
        pages = [page.extract_text() or "" for page in reader.pages]
        if hasattr(source, "close"):
            source.close()
        return "\n\n".join(f"--- Page {i+1} ---\n{t}" for i, t in enumerate(pages))

    except ImportError:
        raise ImportError(
            "PDF extraction requires pdfplumber or PyPDF2. "
            "Install with: pip install pdfplumber"
        )


def _extract_docx(file_path, file_bytes: Optional[bytes]) -> str:
    """Extract text from DOCX preserving heading structure."""
    try:
        from docx import Document

        source = io.BytesIO(file_bytes) if file_bytes else file_path
        doc = Document(source)
        paragraphs = []
        for para in doc.paragraphs:
            if para.style.name.startswith("Heading"):
                level = para.style.name.replace("Heading ", "")
                prefix = "#" * int(level) if level.isdigit() else "##"
                paragraphs.append(f"{prefix} {para.text}")
            else:
                paragraphs.append(para.text)
        return "\n\n".join(p for p in paragraphs if p.strip())

    except ImportError:
        raise ImportError(
            "DOCX extraction requires python-docx. "
            "Install with: pip install python-docx"
        )


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[dict]:
    """
    Split text into overlapping chunks for RAG ingestion.

    Returns list of dicts with 'text', 'chunk_index', 'char_start'.
    """
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # Try to break at sentence boundary
        if end < len(text):
            last_period = text.rfind(".", start, end)
            if last_period > start + chunk_size // 2:
                end = last_period + 1
        chunks.append({
            "text": text[start:end].strip(),
            "chunk_index": idx,
            "char_start": start,
        })
        start = end - overlap
        idx += 1
    return [c for c in chunks if len(c["text"]) > 50]


def clean_text(text: str) -> str:
    """Normalize whitespace, remove headers/footers artifacts."""
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove page number artifacts
    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)
    # Normalize unicode dashes/quotes
    text = text.replace("\u2013", "-").replace("\u2014", "--")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    return text.strip()


def truncate_for_llm(text: str, max_chars: int = 12000) -> str:
    """Truncate text to fit in LLM context window, preserving start and end."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return (
        text[:half]
        + f"\n\n[... {len(text) - max_chars:,} characters truncated for context ...]\n\n"
        + text[-half:]
    )
