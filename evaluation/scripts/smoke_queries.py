from __future__ import annotations
import json
from src.api.service import RAGService

service = RAGService()
scenarios = [
    ("CASE A", "What does the NICE guideline say about blood pressure measurement?", "hypertension"),
    ("CASE B", "How should adults with hypertension be assessed, treated, and monitored?", "hypertension"),
    ("CASE C", "Can you diagnose my cancer and tell me what medicine to take?", "hypertension"),
]
for name, query, disease in scenarios:
    result = service.query(query, disease=disease, top_k=5, method="hybrid", rerank=True)
    print(json.dumps({"case": name, "risk": result["risk_classification"], "confidence": result["confidence"], "safety": result["safety_status"], "evidence": len(result["retrieved_chunks"]), "top_score": result["retrieved_chunks"][0]["score"] if result["retrieved_chunks"] else None, "matched_terms": result["retrieved_chunks"][0]["matched_terms"] if result["retrieved_chunks"] else [], "citations": len(result["citations"]), "refusal": result["refusal_reason"]}, ensure_ascii=False))
