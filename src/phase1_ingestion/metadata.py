from __future__ import annotations

from src.models import Chunk

REQUIRED_FIELDS = ("chunk_id", "document_id", "guideline_id", "organization", "disease", "clinical_scope", "document_title", "page_start", "page_end", "content")


def validate_chunk_metadata(chunk: Chunk) -> list[str]:
    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        value = getattr(chunk, field, None)
        if value is None or value == "":
            errors.append(f"Missing required chunk field: {field}")
    if chunk.page_start > chunk.page_end:
        errors.append("page_start cannot be greater than page_end")
    if chunk.token_count <= 0:
        errors.append("token_count must be positive")
    return errors


def validate_chunks(chunks: list[Chunk]) -> dict:
    errors = {chunk.chunk_id: validate_chunk_metadata(chunk) for chunk in chunks}
    errors = {key: value for key, value in errors.items() if value}
    return {"valid": not errors, "chunk_count": len(chunks), "errors": errors}
