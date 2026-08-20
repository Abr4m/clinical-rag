from __future__ import annotations

from typing import Any


def evidence_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in result.get("retrieved_chunks", []):
        chunk = item["chunk"]
        rows.append({"rank": item["rank"], "score": item["score"], "guideline": chunk["guideline_id"], "disease": chunk["disease"], "section": chunk["section"], "subsection": chunk["subsection"], "recommendation_id": chunk["recommendation_id"], "page": f"{chunk['page_start']}-{chunk['page_end']}", "chunk_id": chunk["chunk_id"], "text": chunk["content"]})
    return rows
