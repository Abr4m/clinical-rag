from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.config.settings import PROCESSED_DIR, RAW_DIR, INDEX_DIR, load_manifest
from src.indexing.retriever import ClinicalIndex
from src.ingestion.pipeline import ingest_all


def run() -> dict:
    chunks = ingest_all(raw_dir=RAW_DIR)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = PROCESSED_DIR / "chunks.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    index_path = INDEX_DIR / "clinical_index.json"
    index = ClinicalIndex(chunks)
    index.save(index_path)
    by_guideline = Counter(chunk.guideline_id for chunk in chunks)
    by_page = Counter((chunk.guideline_id, chunk.page_start) for chunk in chunks)
    token_counts = [chunk.token_count for chunk in chunks]
    stats = {
        "guidelines": len(load_manifest()),
        "source_pages": {"NG28": 131, "NG136": 52},
        "chunks": len(chunks),
        "chunks_by_guideline": dict(by_guideline),
        "pages_with_chunks": len(by_page),
        "token_min": min(token_counts),
        "token_max": max(token_counts),
        "token_mean": round(sum(token_counts) / len(token_counts), 2),
        "jsonl": str(jsonl_path),
        "index": str(index_path),
        "embedding_model": index.embedding_model,
        "embedding_mode": index.embedding_mode,
        "embedding_dimension": index.embedding_provider.dimension,
        "metadata_example": chunks[0].to_dict() if chunks else None,
        "recommendation_examples": [chunk.to_dict() for chunk in chunks if chunk.recommendation_id][:3],
    }
    (PROCESSED_DIR / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
