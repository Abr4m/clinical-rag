from __future__ import annotations

from src.models import ClinicalAnswer, RetrievedEvidence
from src.validation.citations import validate_citations


def validate(answer: ClinicalAnswer, evidence: list[RetrievedEvidence]) -> tuple[bool, list[str]]:
    return validate_citations(answer, evidence)
