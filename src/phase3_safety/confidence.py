from __future__ import annotations

from src.models import RetrievedEvidence, SafetyAssessment
from src.safety.guardrails import evidence_confidence


def score_confidence(evidence: list[RetrievedEvidence], query: str) -> SafetyAssessment:
    return evidence_confidence(evidence, query)
