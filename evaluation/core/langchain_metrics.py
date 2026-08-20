from __future__ import annotations

from statistics import mean
from typing import Iterable

from langchain_core.documents import Document


def precision_at_documents(documents: list[Document], gold_chunk_ids: set[str], k: int) -> float:
    if not gold_chunk_ids:
        return 1.0 if not documents else 0.0
    retrieved = {doc.metadata.get("chunk_id") for doc in documents[:k]}
    return len(retrieved & gold_chunk_ids) / k


def aggregate_precision(rows: Iterable[float]) -> float:
    values = list(rows)
    return round(mean(values), 4) if values else 0.0


def evidence_metadata_integrity(documents: list[Document]) -> bool:
    required = {"chunk_id", "guideline_id", "page_start", "page_end", "retrieval_score"}
    return all(required <= set(document.metadata) for document in documents)
