from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.models import Chunk
from src.phase1_ingestion.metadata import validate_chunks


def write_jsonl(chunks: list[Chunk], path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    return {"path": str(path), "rows": len(chunks)}


def traceability_report(chunks: list[Chunk]) -> dict:
    validation = validate_chunks(chunks)
    return {
        "valid": validation["valid"],
        "chunk_count": len(chunks),
        "guidelines": dict(Counter(chunk.guideline_id for chunk in chunks)),
        "page_ranges": [{"chunk_id": chunk.chunk_id, "guideline_id": chunk.guideline_id, "page_start": chunk.page_start, "page_end": chunk.page_end, "section": chunk.section, "recommendation_id": chunk.recommendation_id} for chunk in chunks],
        "validation": validation,
    }
