from __future__ import annotations

from typing import Any


def orchestrate(service: Any, query: str, disease: str | None = None, top_k: int = 5, method: str = "hybrid", rerank: bool = True) -> dict:
    """Run risk -> retrieval -> confidence -> grounded generation -> validation -> safety decision."""
    return service.query(query=query, disease=disease, top_k=top_k, method=method, rerank=rerank)
