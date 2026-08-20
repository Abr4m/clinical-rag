from __future__ import annotations

from src.config.settings import Guideline, guideline_by_id, load_manifest

__all__ = ["Guideline", "load_manifest", "guideline_by_id"]


def validate_manifest() -> list[Guideline]:
    """Load and validate the manifest as the single source of guideline truth."""
    guidelines = load_manifest()
    identifiers = [item.guideline_id for item in guidelines]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Manifest contains duplicate guideline_id values")
    return guidelines
