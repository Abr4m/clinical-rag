from __future__ import annotations

import json
from pathlib import Path

from src.config.settings import PROCESSED_DIR, RAW_DIR
from src.ingestion.pipeline import ingest_all
from src.phase1_ingestion.metadata import validate_chunks
from src.phase1_ingestion.output import traceability_report, write_jsonl
from src.phase1_ingestion.registry import validate_manifest


def run() -> dict:
    manifest = validate_manifest()
    chunks = ingest_all(raw_dir=RAW_DIR)
    output = write_jsonl(chunks, PROCESSED_DIR / "chunks.jsonl")
    validation = validate_chunks(chunks)
    traceability = traceability_report(chunks)
    stats = {"guidelines": len(manifest), "chunks": len(chunks), "jsonl": output, "validation": validation, "traceability": traceability}
    (PROCESSED_DIR / "traceability.json").write_text(json.dumps(traceability, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
