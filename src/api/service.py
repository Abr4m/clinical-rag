from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from src.config.settings import INDEX_DIR, load_manifest
from src.indexing.retriever import ClinicalIndex
from src.phase2_retrieval.index_builder import build_index
from src.phase2_retrieval.retrieval import RetrievalEngine
from src.phase3_safety.disease_classifier import AMBIGUOUS, UNSUPPORTED, DiseaseClassifier
from src.phase3_safety.generator import GroundedGenerator
from src.models import SafetyAssessment
from src.safety.guardrails import classify_input, evidence_confidence
from src.validation.citations import unsupported_claim_rate, validate_citations


logger = logging.getLogger("clinical_rag.service")


class RAGService:
    """Application orchestration with automatic routing and hidden retrieval controls."""

    DEFAULT_METHOD = "hybrid"
    MIN_CLASSIFICATION_CONFIDENCE = 0.70

    def __init__(self, index_path: Path | None = None):
        path = index_path or (INDEX_DIR / "clinical_index.json")
        if not path.exists():
            from src.ingestion.run_ingestion import run
            run()
        self.legacy_index = ClinicalIndex.load(path)
        try:
            self.retrieval = RetrievalEngine(index_path=path)
            if self.retrieval.chroma.count == 0:
                build_index(reset=True)
                self.retrieval = RetrievalEngine(index_path=path)
            self.vector_store = "chromadb"
        except Exception:
            logger.exception("retrieval_initialization_failed; using legacy index fallback")
            self.retrieval = None
            self.vector_store = "legacy-index-fallback"
        self.generator = GroundedGenerator()
        self.classifier = DiseaseClassifier(llm=self.generator.llm, min_confidence=self.MIN_CLASSIFICATION_CONFIDENCE)
        self.manifest = load_manifest()
        self.embedding_model = self.retrieval.chroma.embedder.model_name if self.retrieval is not None else self.legacy_index.embedding_model
        self.indexed_chunks = self.retrieval.chroma.count if self.retrieval is not None else len(self.legacy_index.chunks)

    @staticmethod
    def _choose_top_k(query: str) -> int:
        """Deterministic baseline policy; evaluation compares it with fixed k values."""
        terms = re.findall(r"[\w']+", query.lower())
        complex_markers = (" and ", " plus ", "pathway", "management", "assessment", "كيف", "وما", "وكيف")
        if len(terms) >= 14 or any(marker in f" {query.lower()} " for marker in complex_markers):
            return 5
        return 3

    def _retrieve(self, query: str, disease: str, top_k: int) -> list:
        if self.retrieval is not None:
            return self.retrieval.hybrid(query, top_k=top_k, disease=disease, rerank=True)
        return self.legacy_index.search(query, method=self.DEFAULT_METHOD, top_k=top_k, disease=disease, rerank=True)

    def query(self, query: str, disease: str | None = None, top_k: int | None = None, method: str | None = None, rerank: bool | None = None) -> dict[str, Any]:
        # Optional parameters remain accepted by this internal method only for old evaluation callers.
        query = " ".join(query.split())
        classification = self.classifier.classify(query)
        selected_top_k = self._choose_top_k(query)
        evidence: list = []
        if classification.disease in {UNSUPPORTED, AMBIGUOUS}:
            # Run the safety gate independently of routing so emergencies and
            # explicit out-of-scope topics receive the correct refusal reason.
            input_assessment = classify_input(query, None, self.manifest)
            if input_assessment.risk_classification != "REFUSE_REDIRECT":
                input_assessment = SafetyAssessment(
                    "REFUSE_REDIRECT",
                    "REFUSED",
                    "INSUFFICIENT EVIDENCE",
                    "I can currently answer questions about hypertension and type 2 diabetes only. Please rephrase with a supported clinical topic.",
                )
        else:
            input_assessment = classify_input(query, classification.disease, self.manifest)
            if input_assessment.risk_classification != "REFUSE_REDIRECT":
                evidence = self._retrieve(query, classification.disease, selected_top_k)
        evidence_assessment = evidence_confidence(evidence, query) if input_assessment.risk_classification != "REFUSE_REDIRECT" else input_assessment
        if input_assessment.risk_classification == "NEEDS_CAUTION" and evidence_assessment.safety_status != "REFUSED":
            evidence_assessment.confidence = "LOW"
        answer = self.generator.generate(query, evidence, evidence_assessment)
        citation_ok, citation_errors = validate_citations(answer, evidence)
        claim_rate, unsupported = unsupported_claim_rate(answer, evidence)
        if answer.safety_status != "REFUSED" and (not citation_ok or claim_rate > 0.0):
            answer.safety_status = "REFUSED"
            answer.confidence = "INSUFFICIENT EVIDENCE"
            answer.refusal_reason = "Post-generation safety validation failed; the answer was withheld."
        elif answer.safety_status != "REFUSED":
            answer.safety_status = "VALIDATED_LLM" if answer.safety_status == "LLM_PENDING_VALIDATION" else "VALIDATED_FALLBACK"
        return {
            "query": query,
            "detected_disease": classification.disease,
            "classification_confidence": classification.confidence,
            "classification_method": classification.method,
            "risk_classification": input_assessment.risk_classification,
            "retrieved_chunks": [item.to_dict() for item in evidence],
            "retrieval_method": "hybrid_reranked" if evidence else "hybrid",
            "selected_top_k": selected_top_k,
            "vector_store": self.vector_store,
            "llm_model": self.generator.llm.model,
            "llm_available": self.generator.llm.available(),
            "confidence": answer.confidence,
            "generated_answer": answer.to_dict(),
            "citations": [citation.to_dict() for citation in answer.citations],
            "safety_status": answer.safety_status,
            "refusal_reason": answer.refusal_reason or input_assessment.reason,
            "citation_validation": {"valid": citation_ok, "errors": citation_errors},
            "unsupported_claim_rate": claim_rate,
            "unsupported_claims": unsupported,
        }
