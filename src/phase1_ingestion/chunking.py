from __future__ import annotations

from src.config.settings import Guideline
from src.ingestion.pipeline import ExtractedPage
from src.ingestion.pipeline import chunk_pages as _chunk_pages
from src.models import Chunk


def clinical_chunks(pages: list[ExtractedPage], guideline: Guideline, source_sha256: str, target_tokens: int = 620, overlap_tokens: int = 70) -> list[Chunk]:
    """Split clinically coherent text without merging unrelated recommendations."""
    return _chunk_pages(pages, guideline, source_sha256, target_tokens, overlap_tokens)
