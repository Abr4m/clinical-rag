from __future__ import annotations

from src.models import ClinicalAnswer, RetrievedEvidence
from src.validation.citations import unsupported_claim_rate, validate_citations


def verify_claims(answer: ClinicalAnswer, evidence: list[RetrievedEvidence]) -> tuple[float, list[str]]:
    return unsupported_claim_rate(answer, evidence)


def validate_citations_against_evidence(answer: ClinicalAnswer, evidence: list[RetrievedEvidence]) -> tuple[bool, list[str]]:
    return validate_citations(answer, evidence)


def safety_decision(answer: ClinicalAnswer, citation_valid: bool, unsupported_rate: float) -> str:
    if answer.safety_status == "REFUSED" or not citation_valid or unsupported_rate > 0.0:
        return "REFUSED"
    return "VALIDATED"
