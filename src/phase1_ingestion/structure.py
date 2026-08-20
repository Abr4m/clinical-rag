from __future__ import annotations

from src.ingestion.pipeline import ExtractedPage
from src.ingestion.pipeline import annotate_structure as detect_structure
from src.ingestion.pipeline import clean_pages as clean_extraction_artifacts


def detect_sections(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    return detect_structure(pages)


def detect_subsections(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    return detect_structure(pages)


def detect_recommendations(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    return detect_structure(pages)
