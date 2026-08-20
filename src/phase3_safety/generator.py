from __future__ import annotations

from src.generation.grounded import generate_grounded_answer
from src.models import ClinicalAnswer, RetrievedEvidence, SafetyAssessment
from src.phase3_safety.llm_client import LocalLLMClient
from src.phase3_safety.prompting import build_prompt


class GroundedGenerator:
    def __init__(self, llm: LocalLLMClient | None = None):
        self.llm = llm or LocalLLMClient()

    def generate(self, query: str, evidence: list[RetrievedEvidence], assessment: SafetyAssessment) -> ClinicalAnswer:
        fallback = generate_grounded_answer(query, evidence, assessment)
        if fallback.safety_status == "REFUSED" or not evidence:
            return fallback
        system_prompt, user_prompt = build_prompt(query, evidence)
        llm_text = self.llm.generate(system_prompt, user_prompt)
        if not llm_text:
            fallback.safety_status = "VALIDATED_FALLBACK"
            return fallback
        citations = fallback.citations
        return ClinicalAnswer(
            recommendation=llm_text.strip(),
            supporting_evidence=fallback.supporting_evidence,
            confidence=fallback.confidence,
            safety_status="LLM_PENDING_VALIDATION",
            citations=citations,
            refusal_reason=None,
            claims=[llm_text.strip()],
        )
