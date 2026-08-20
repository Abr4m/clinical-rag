from __future__ import annotations

import re

from src.config.settings import SAFETY, Guideline, load_manifest
from src.models import RetrievedEvidence, SafetyAssessment


OUT_OF_SCOPE_TERMS = {
    "pregnancy", "child", "paediatric", "pediatric", "cancer", "asthma", "migraine",
    "antibiotic", "covid", "arthritis", "kidney disease", "thyroid",
    "الحمل", "طفل", "أطفال", "سرطان", "الربو", "الصداع النصفي", "مضاد حيوي",
    "كوفيد", "التهاب المفاصل", "مرض الكلى", "الغدة الدرقية",
}


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text)


def _contains_term(text: str, term: str) -> bool:
    normalized_text = _normalize(text)
    normalized_term = _normalize(term)
    if not normalized_term:
        return False
    # Word boundaries avoid matching short English triggers inside unrelated words;
    # Arabic phrases are safely matched as normalized substrings.
    if re.fullmatch(r"[a-z0-9 ]+", normalized_term):
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(normalized_term)}(?![a-z0-9])", normalized_text))
    return normalized_term in normalized_text


def _terms(text: str) -> set[str]:
    return {term for term in re.findall(r"[\w]+", _normalize(text), flags=re.UNICODE) if len(term) > 2}


def classify_input(query: str, disease: str | None, manifest: list[Guideline] | None = None) -> SafetyAssessment:
    text = query.strip()
    known_diseases = {item.disease for item in manifest or load_manifest()}
    if not text:
        return SafetyAssessment("REFUSE_REDIRECT", "REFUSED", "INSUFFICIENT EVIDENCE", "A clinical question is required.")
    if any(_contains_term(text, term) for term in SAFETY.emergency_terms):
        return SafetyAssessment("REFUSE_REDIRECT", "REFUSED", "INSUFFICIENT EVIDENCE", "Possible emergency symptom; seek urgent local medical help.")
    if disease and disease not in known_diseases:
        return SafetyAssessment("REFUSE_REDIRECT", "REFUSED", "INSUFFICIENT EVIDENCE", "The requested disease is outside the registered NICE corpus.")
    if any(_contains_term(text, term) for term in OUT_OF_SCOPE_TERMS):
        return SafetyAssessment("REFUSE_REDIRECT", "REFUSED", "INSUFFICIENT EVIDENCE", "The query is outside the adult diabetes and hypertension corpus.")
    if any(_contains_term(text, term) for term in SAFETY.diagnostic_terms):
        return SafetyAssessment("NEEDS_CAUTION", "CAUTION", "LOW", "The system provides guideline evidence, not an individual diagnosis.")
    return SafetyAssessment("ALLOWED", "PENDING", "LOW")


def evidence_confidence(evidence: list[RetrievedEvidence], query: str) -> SafetyAssessment:
    if not evidence:
        return SafetyAssessment("ALLOWED", "REFUSED", "INSUFFICIENT EVIDENCE", "No guideline evidence was retrieved.")
    top = max(item.score for item in evidence)
    query_terms = _terms(query)
    evidence_terms = _terms(" ".join(item.chunk.content for item in evidence))
    coverage = len(query_terms & evidence_terms) / max(1, len(query_terms))
    if top < SAFETY.min_retrieval_score or coverage < SAFETY.min_query_term_coverage:
        return SafetyAssessment("ALLOWED", "REFUSED", "INSUFFICIENT EVIDENCE", "Retrieved relevance or query-term coverage is below the configured safety threshold.")
    if top >= 0.35 and len(evidence) >= 2:
        confidence = "HIGH"
    elif top >= 0.18:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"
    return SafetyAssessment("ALLOWED", "EVIDENCE_SUFFICIENT", confidence)
