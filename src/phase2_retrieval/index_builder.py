from __future__ import annotations

import json
from pathlib import Path

from src.config.settings import INDEX_DIR, PROCESSED_DIR
from src.models import Chunk
from src.indexing.embeddings import DEFAULT_EMBEDDING_MODEL
from src.phase2_retrieval.chroma_store import ChromaStore


def load_chunks(path: Path = PROCESSED_DIR / "chunks.jsonl") -> list[Chunk]:
    return [Chunk.from_dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_index(reset: bool = True) -> dict:
    chunks = load_chunks()
    store = ChromaStore(embedding_model=DEFAULT_EMBEDDING_MODEL)
    if reset:
        store.reset()
    upserted = store.upsert(chunks)
    stats = {
        "collection": store.collection_name,
        "persist_path": str(store.path),
        "count": store.count,
        "upserted": upserted,
        "embedding_model": store.embedder.model_name,
        "embedding_mode": store.embedder.mode,
        "embedding_dimension": store.embedder.dimension,
    }
    (INDEX_DIR / "chroma_statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    print(json.dumps(build_index(), ensure_ascii=False, indent=2))
