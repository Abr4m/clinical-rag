from __future__ import annotations

import re

from src.models import ClinicalAnswer, RetrievedEvidence


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    return re.sub(r"\s+", " ", text)


def _tokens(text: str) -> set[str]:
    return {term for term in re.findall(r"[\w]+", _normalize(text), flags=re.UNICODE) if len(term) > 3}


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?؟؛])\s+|\n+", text) if part.strip()]


def validate_citations(answer: ClinicalAnswer, evidence: list[RetrievedEvidence]) -> tuple[bool, list[str]]:
    by_id = {item.chunk.chunk_id: item.chunk for item in evidence}
    errors: list[str] = []
    if answer.safety_status != "REFUSED" and evidence and not answer.citations:
        errors.append("A disclosed answer must include at least one citation to retrieved evidence.")
    for citation in answer.citations:
        chunk = by_id.get(citation.chunk_id)
        if chunk is None:
            errors.append(f"Citation references a chunk not in retrieved evidence: {citation.chunk_id}")
            continue
        expected = {
            "guideline_id": (citation.guideline_id, chunk.guideline_id),
            "document_title": (citation.document_title, chunk.document_title),
            "page_start": (citation.page_start, chunk.page_start),
            "page_end": (citation.page_end, chunk.page_end),
        }
        for field, (actual, wanted) in expected.items():
            if actual != wanted:
                errors.append(f"Citation {citation.chunk_id} has invalid {field}: {actual!r} != {wanted!r}")
        if citation.recommendation_id and citation.recommendation_id != chunk.recommendation_id:
            errors.append(f"Citation {citation.chunk_id} has invalid recommendation_id")
    return not errors, errors


def unsupported_claim_rate(answer: ClinicalAnswer, evidence: list[RetrievedEvidence]) -> tuple[float, list[str]]:
    corpus_tokens = _tokens(" ".join(item.chunk.content for item in evidence))
    unsupported: list[str] = []
    claims: list[str] = []
    for claim in answer.claims:
        claims.extend(_sentences(claim) or [claim.strip()])
    for claim in claims:
        claim_tokens = _tokens(claim)
        if claim_tokens and len(claim_tokens & corpus_tokens) / len(claim_tokens) < 0.45:
            unsupported.append(claim)
    total = max(1, len(claims))
    return len(unsupported) / total, unsupported
