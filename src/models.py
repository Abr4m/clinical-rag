from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    guideline_id: str
    organization: str
    disease: str
    clinical_scope: str
    document_title: str
    section: str | None
    subsection: str | None
    recommendation_id: str | None
    page_start: int
    page_end: int
    publication_date: str | None
    last_updated: str | None
    source_url: str | None
    content: str
    token_count: int
    source_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(**data)


@dataclass
class RetrievedEvidence:
    chunk: Chunk
    score: float
    rank: int
    method: str
    matched_terms: list[str] = field(default_factory=list)

    # Original retrieval score before intent calibration
    retrieval_score: float | None = None

    # Intent-aware answerability score
    relevance_score: float | None = None

    # Human-readable relevance classification
    relevance_label: str | None = None

    def __post_init__(self):
        # Preserve backward compatibility with existing retrieval code.
        if self.retrieval_score is None:
            self.retrieval_score = self.score

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": round(float(self.score), 6),
            "retrieval_score": (
                round(float(self.retrieval_score), 6)
                if self.retrieval_score is not None
                else None
            ),
            "relevance_score": (
                round(float(self.relevance_score), 6)
                if self.relevance_score is not None
                else None
            ),
            "relevance_label": self.relevance_label,
            "method": self.method,
            "matched_terms": self.matched_terms,
            "chunk": self.chunk.to_dict(),
        }

@dataclass
class Citation:
    guideline_id: str
    document_title: str
    section: str | None
    page_start: int
    page_end: int
    chunk_id: str
    recommendation_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SafetyAssessment:
    risk_classification: str
    safety_status: str
    confidence: str
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClinicalAnswer:
    recommendation: str
    supporting_evidence: str
    confidence: str
    safety_status: str
    citations: list[Citation]
    refusal_reason: str | None = None
    claims: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendation": self.recommendation,
            "supporting_evidence": self.supporting_evidence,
            "confidence": self.confidence,
            "safety_status": self.safety_status,
            "citations": [citation.to_dict() for citation in self.citations],
            "refusal_reason": self.refusal_reason,
            "claims": self.claims,
        }
