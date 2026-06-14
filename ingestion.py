"""
Document ingestion — PDF text extraction, plain-text cleaning.
"""
import io
import re
from pathlib import Path


def extract_text(filename: str, content: bytes) -> str:
    """Route to the correct extractor based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(content)
    elif ext in (".txt", ".md", ".rst", ".csv"):
        return _extract_text(content)
    else:
        # Best-effort UTF-8 decode for unknown types
        try:
            return content.decode("utf-8", errors="replace")
        except Exception:
            return ""


def _extract_pdf(content: bytes) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
        return _clean_text("\n\n".join(pages))
    except Exception as e:
        raise ValueError(f"PDF extraction failed: {e}")


def _extract_text(content: bytes) -> str:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return _clean_text(content.decode(enc))
        except UnicodeDecodeError:
            continue
    return _clean_text(content.decode("utf-8", errors="replace"))


def _clean_text(text: str) -> str:
    """Normalize whitespace and remove junk characters."""
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove non-printable except newlines/tabs
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def preview(text: str, chars: int = 300) -> str:
    """Return a short human-readable preview of extracted text."""
    snippet = text[:chars].strip()
    if len(text) > chars:
        snippet += "…"
    return snippet
