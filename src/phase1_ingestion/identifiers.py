from __future__ import annotations

import hashlib


def deterministic_id(guideline_id: str, page_start: int, page_end: int, ordinal: int, content: str) -> str:
    digest = hashlib.sha1(f"{guideline_id}|{page_start}|{page_end}|{ordinal}|{content}".encode("utf-8")).hexdigest()[:12]
    return f"{guideline_id.lower()}-chunk-{digest}"
