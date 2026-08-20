from __future__ import annotations

from pathlib import Path
import subprocess

from src.ingestion.pipeline import ExtractedPage, extract_pages as _extract_pages
from src.ingestion.pipeline import sha256_file


def extract_pdf_pages(pdf_path: Path) -> list[ExtractedPage]:
    """Extract text page-by-page while preserving original PDF page numbers."""
    return _extract_pages(pdf_path)


def source_hash(pdf_path: Path) -> str:
    return sha256_file(pdf_path)


def extraction_backend() -> str:
    """Expose the selected backend for audit logs."""
    try:
        import pypdf  # noqa: F401
        return "pypdf-with-pdftotext-fallback"
    except ImportError:
        return "pdftotext"
