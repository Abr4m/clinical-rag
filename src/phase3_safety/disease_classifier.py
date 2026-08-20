from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from src.phase3_safety.llm_client import LLMClient

SUPPORTED_DISEASES = ("hypertension", "type_2_diabetes")
UNSUPPORTED = "unsupported"
AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class DiseaseClassification:
    disease: str
    confidence: float
    method: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "disease": self.disease,
            "confidence": round(float(self.confidence), 4),
            "method": self.method,
            "reason": self.reason,
        }


# These are retrieval-routing signals, not a medical knowledge base. They are intentionally broad,
# bilingual, and supplemented by fuzzy matching so that routing does not depend on exact questions.
_KEYWORDS: dict[str, tuple[str, ...]] = {
    "hypertension": (
        "hypertension", "high blood pressure", "blood pressure", "bp", "ضغط الدم", "ضغط عالي",
        "ضغط مرتفع", "الضغط", "ضغطى", "ضغطي", "tension", "blood presure", "hypertention",
    ),
    "type_2_diabetes": (
        "type 2 diabetes", "type 2 diabetic", "diabetes mellitus", "diabetes", "diabetic", "hba1c",
        "blood sugar", "high sugar", "sugar disease", "السكري", "السكر", "السكرى", "السكري النوع الثاني",
        "النوع الثاني من السكري", "سكر الدم", "السكر التراكمي", "الأنسولين", "انسولين", "insulin", "metformin", "metformin", "glp", "sglt", "dpp", "sulfonylurea", "pioglitazone",
    ),
}

_OUT_OF_SCOPE = (
    "asthma", "cancer", "migraine", "pregnancy", "covid", "arthritis", "kidney disease", "thyroid",
    "الربو", "السرطان", "الصداع النصفي", "الحمل", "الكلى", "الغدة الدرقية",
)


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text)


def _keyword_score(text: str, keywords: tuple[str, ...]) -> float:
    normalized = _normalize(text)
    score = 0.0
    for keyword in keywords:
        key = _normalize(keyword)
        if key in normalized:
            score = max(score, 1.0 if " " in key else 0.72)
            continue
        # Fuzzy token matching absorbs common misspellings without mapping arbitrary queries.
        for token in normalized.split():
            if len(key) >= 5 and SequenceMatcher(None, token, key).ratio() >= 0.86:
                score = max(score, 0.55)
    return score


def _heuristic_classify(query: str) -> DiseaseClassification:
    text = _normalize(query)
    if any(term in text for term in map(_normalize, _OUT_OF_SCOPE)):
        return DiseaseClassification(UNSUPPORTED, 0.98, "scope_guard", "The query names a disease outside the registered corpus.")
    scores = {disease: _keyword_score(text, keywords) for disease, keywords in _KEYWORDS.items()}
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_disease, best_score = ordered[0]
    second_score = ordered[1][1]
    if best_score == 0:
        return DiseaseClassification(AMBIGUOUS, 0.42, "heuristic", "No supported disease signal was detected.")
    if best_score < 0.55 or best_score - second_score < 0.12:
        return DiseaseClassification(AMBIGUOUS, 0.58, "heuristic", "Disease signals are weak or ambiguous.")
    confidence = min(0.94, 0.68 + 0.22 * best_score + 0.08 * (best_score - second_score))
    return DiseaseClassification(best_disease, confidence, "heuristic", "Supported disease terminology or a close variant was detected.")


def _parse_llm(text: str) -> DiseaseClassification | None:
    try:
        payload = json.loads(text.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    disease = str(payload.get("disease", "")).strip().lower()
    if disease not in SUPPORTED_DISEASES and disease not in {UNSUPPORTED, AMBIGUOUS}:
        return None
    try:
        confidence = max(0.0, min(1.0, float(payload.get("confidence", 0.0))))
    except (TypeError, ValueError):
        return None
    if disease in SUPPORTED_DISEASES and confidence < 0.70:
        disease = AMBIGUOUS
    return DiseaseClassification(disease, confidence, "llm", str(payload.get("reason", "Structured classifier output.")))


class DiseaseClassifier:
    def __init__(self, llm: LLMClient | None = None, min_confidence: float = 0.70, use_llm: bool = True):
        self.llm = llm or LLMClient()
        self.min_confidence = min_confidence
        self.use_llm = use_llm

    def classify(self, query: str) -> DiseaseClassification:
        heuristic = _heuristic_classify(query)
        if heuristic.disease == UNSUPPORTED:
            return heuristic
        system = (
            "You are a strict medical RAG router. Classify only the topic, never diagnose. "
            "Return JSON only with disease, confidence, and reason. Allowed disease values: "
            "hypertension, type_2_diabetes, unsupported, ambiguous. Use unsupported for any disease "
            "outside hypertension and adult type 2 diabetes, and ambiguous when evidence is insufficient."
        )
        user = f"Classify this user question for retrieval routing:\n{query}"
        parsed = _parse_llm(self.llm.generate(system, user) or "") if self.use_llm else None
        selected = parsed or heuristic
        if selected.disease in SUPPORTED_DISEASES and selected.confidence < self.min_confidence:
            return DiseaseClassification(AMBIGUOUS, selected.confidence, selected.method, "Classifier confidence is below the routing threshold.")
        return selected
