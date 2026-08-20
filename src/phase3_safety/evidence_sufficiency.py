from __future__ import annotations

from src.config.settings import SAFETY
from src.models import RetrievedEvidence


def is_sufficient(evidence: list[RetrievedEvidence], confidence: str) -> bool:
    if len(evidence) < SAFETY.min_evidence_chunks:
        return False
    return confidence != "INSUFFICIENT EVIDENCE"
