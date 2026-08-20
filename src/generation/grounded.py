from __future__ import annotations

from src.models import ClinicalAnswer, Citation, RetrievedEvidence, SafetyAssessment
from src.phase2_retrieval.query_intent import detect_query_intent

DISCLAIMER = "This evidence display is decision support, not a diagnosis or a substitute for clinical judgement. Verify the cited NICE source and consider the individual context."


def _citation(evidence: RetrievedEvidence) -> Citation:
    chunk = evidence.chunk
    return Citation(chunk.guideline_id, chunk.document_title, chunk.section, chunk.page_start, chunk.page_end, chunk.chunk_id, chunk.recommendation_id)


def generate_grounded_answer(query: str, evidence: list[RetrievedEvidence], assessment: SafetyAssessment) -> ClinicalAnswer:
    if assessment.safety_status == "REFUSED" or assessment.confidence == "INSUFFICIENT EVIDENCE":
        reason = assessment.reason or "The available NICE evidence is insufficient to answer safely."
        return ClinicalAnswer(
            recommendation="I cannot safely answer this question from the registered NICE evidence.",
            supporting_evidence=f"No answer was generated because the clinical safety workflow requires refusal. {reason}",
            confidence="INSUFFICIENT EVIDENCE",
            safety_status="REFUSED",
            citations=[],
            refusal_reason=reason,
            claims=[],
        )
    citations = [_citation(item) for item in evidence]
    excerpts = []
    for item in evidence[:3]:
        label = f"[{item.chunk.guideline_id}, pp. {item.chunk.page_start}-{item.chunk.page_end}, {item.chunk.chunk_id}]"
        excerpts.append(f"{label} {item.chunk.content}")
    intent = detect_query_intent(query)
    if intent.name == "symptoms":
        recommendation = "The retrieved NICE evidence refers to symptoms related to hyperglycaemia in adults with type 2 diabetes, but the supplied passages do not enumerate a general symptom list. Review the cited pages and use an approved symptom/diagnosis source for a complete symptom overview."
    elif intent.name == "diagnosis":
        recommendation = "The retrieved NICE evidence relevant to diagnosis is presented below. It should be interpreted with the cited section and page context; this system does not diagnose or individualise treatment."
    elif intent.name == "treatment":
        recommendation = "The retrieved NICE treatment evidence is presented below. It should be interpreted with the cited section and page context; this system does not prescribe or individualise treatment."
    else:
        recommendation = "The registered NICE evidence relevant to the question is presented below. It should be interpreted with the cited section and page context; this system does not diagnose or individualise treatment."
    supporting = "\n\n".join(excerpts) + f"\n\n{DISCLAIMER}"
    claims = [item.chunk.content for item in evidence[:3]]
    return ClinicalAnswer(recommendation, supporting, assessment.confidence, "VALIDATED_PENDING", citations, None, claims)
