from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app
from src.config.settings import load_manifest
from src.indexing.retriever import ClinicalIndex
from src.ingestion.pipeline import ExtractedPage, annotate_structure, clean_pages, chunk_pages
from src.models import Chunk, Citation, ClinicalAnswer, RetrievedEvidence
from src.safety.guardrails import classify_input, evidence_confidence
from src.validation.citations import unsupported_claim_rate, validate_citations
from src.phase2_retrieval.chroma_store import ChromaStore
from src.phase3_safety.llm_client import LocalLLMClient
from src.evaluation_langchain import build_langchain_evaluation_runnable
from src.phase4_application.evidence_panel import evidence_rows
from src.phase2_retrieval.retrieval import RetrievalEngine
from src.phase2_retrieval.query_intent import detect_query_intent, relevance_for_chunk
from src.phase2_retrieval.reranking import Reranker
from src.phase3_safety.prompting import build_prompt
from src.phase3_safety.generator import _compact_response, MAX_RESPONSE_WORDS


ROOT = Path(__file__).resolve().parents[1]


def synthetic_chunk(content: str = "Measure blood pressure in adults with hypertension.", disease: str = "hypertension") -> Chunk:
    return Chunk("chunk-1", "doc-1", "NICE-NG136", "NICE", disease, "adult_hypertension", "Hypertension in adults", "1 Diagnosis", "Measurement", "1.1", 10, 10, "2019-08-28", "2026-02-26", "https://www.nice.org.uk/guidance/ng136", content, len(content.split()), "sha")


def test_manifest_has_two_registered_guidelines():
    manifest = load_manifest(ROOT / "data" / "manifest.json")
    assert {item.guideline_id for item in manifest} == {"NICE-NG28", "NICE-NG136"}


def test_cleaning_removes_repeated_artifact_but_keeps_content():
    pages = [ExtractedPage(1, "Repeated header\n1.1 Measure blood pressure."), ExtractedPage(2, "Repeated header\n1.2 Offer treatment.")]
    cleaned = clean_pages(pages)
    assert "Repeated header" not in cleaned[0].text
    assert "Measure blood pressure" in cleaned[0].text


def test_structure_and_chunk_metadata_are_traceable():
    pages = annotate_structure([ExtractedPage(3, "1 Diagnosis\n1.1 Measurement\n1.1.1 Measure blood pressure.")])
    chunks = chunk_pages(pages, load_manifest(ROOT / "data" / "manifest.json")[1], "sha", target_tokens=8, overlap_tokens=2)
    assert chunks
    assert chunks[0].page_start == 3
    assert chunks[0].guideline_id == "NICE-NG136"
    assert chunks[0].chunk_id.startswith("nice-ng136")


def test_real_processed_chunks_exist_and_target_size_is_reasonable():
    path = ROOT / "data" / "processed" / "chunks.jsonl"
    assert path.exists()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 20
    assert all(0 < row["page_start"] <= row["page_end"] for row in rows)
    assert sum(1 for row in rows if row["recommendation_id"]) > 0


def test_persisted_index_records_embedding_model():
    payload = json.loads((ROOT / "data" / "index" / "clinical_index.json").read_text(encoding="utf-8"))
    assert payload["embedding_model"] in {"BAAI/bge-m3", "sentence-transformers/all-MiniLM-L6-v2"}
    assert payload["embedding_mode"] in {"bge-m3-dense", "sentence-transformer", "tfidf-fallback"}
    assert payload["embedding_dimension"] and payload["embedding_dimension"] > 0


def test_all_retrieval_methods_return_ranked_evidence():
    index = ClinicalIndex([synthetic_chunk(), synthetic_chunk("Use HbA1c measurement for type 2 diabetes.", "type_2_diabetes")])
    for method in ("semantic", "bm25", "hybrid"):
        results = index.search("blood pressure", method=method, top_k=2, disease="hypertension", rerank=True)
        assert results and results[0].rank == 1
        assert results[0].chunk.disease == "hypertension"


def test_refusal_for_out_of_scope_and_emergency_queries():
    assert classify_input("What is the treatment for asthma?", "hypertension").safety_status == "REFUSED"
    assert classify_input("I have chest pain", "hypertension").risk_classification == "REFUSE_REDIRECT"


def test_confidence_refuses_empty_evidence():
    assessment = evidence_confidence([], "blood pressure")
    assert assessment.confidence == "INSUFFICIENT EVIDENCE"
    assert assessment.safety_status == "REFUSED"


def test_citation_validation_and_claim_rate():
    chunk = synthetic_chunk()
    evidence = [RetrievedEvidence(chunk, 0.8, 1, "hybrid", ["blood", "pressure"])]
    citation = Citation(chunk.guideline_id, chunk.document_title, chunk.section, chunk.page_start, chunk.page_end, chunk.chunk_id, chunk.recommendation_id)
    answer = ClinicalAnswer("Evidence", chunk.content, "HIGH", "VALIDATED_PENDING", [citation], claims=[chunk.content])
    assert validate_citations(answer, evidence)[0]
    assert unsupported_claim_rate(answer, evidence)[0] == 0.0


def test_chromadb_collection_contains_real_chunks():
    store = ChromaStore()
    assert store.count >= 20
    results = store.query("blood pressure measurement", top_k=3, disease="hypertension")
    assert results and results[0].chunk.guideline_id == "NICE-NG136"


def test_evidence_panel_preserves_retrieved_chunk_fields():
    engine = RetrievalEngine(index_path=ROOT / "data" / "index" / "clinical_index.json")
    evidence = engine.semantic("blood pressure measurement", 3, "hypertension")
    payload = {"retrieved_chunks": [item.to_dict() for item in evidence]}
    rows = evidence_rows(payload)
    assert rows
    assert {"rank", "score", "guideline", "disease", "section", "subsection", "recommendation_id", "page", "chunk_id", "text"} <= set(rows[0])
    assert rows[0]["text"] == evidence[0].chunk.content


def test_langchain_adapter_preserves_clinical_metadata():
    engine = RetrievalEngine(index_path=ROOT / "data" / "index" / "clinical_index.json")
    runnable = build_langchain_evaluation_runnable(engine, "semantic", 3, "hypertension", False)
    output = runnable.invoke("blood pressure measurement")
    assert output["documents"]
    assert {"chunk_id", "guideline_id", "page_start", "page_end", "retrieval_score"} <= set(output["documents"][0].metadata)


def test_local_llm_client_is_safe_when_ollama_is_unavailable():
    client = LocalLLMClient(base_url="http://127.0.0.1:9", timeout=1)
    assert client.generate("system", "user") is None


def test_api_health_and_query():
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["indexed_chunks"] >= 20
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    response = client.post("/query", json={"query": "What does the guideline say about asthma?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["detected_disease"] == "unsupported"
    assert payload["risk_classification"] == "REFUSE_REDIRECT"
    assert payload["safety_status"] == "REFUSED"
    assert "latency_ms" in payload
    supported = client.post("/query", json={"query": "How can adults control high blood pressure?"})
    assert supported.status_code == 200
    supported_payload = supported.json()
    assert supported_payload["detected_disease"] == "hypertension"
    assert supported_payload["selected_top_k"] in {3, 5}



def test_automatic_disease_classifier_supports_bilingual_and_fuzzy_routing():
    from src.phase3_safety.disease_classifier import DiseaseClassifier

    classifier = DiseaseClassifier(llm=None)
    assert classifier.classify("How can I control high blood presure?").disease == "hypertension"
    assert classifier.classify("ما أعراض مرض السكر النوع الثاني؟").disease == "type_2_diabetes"
    assert classifier.classify("What are the symptoms of asthma?").disease == "unsupported"


def test_public_query_contract_rejects_internal_retrieval_controls():
    client = TestClient(app)
    response = client.post("/query", json={"query": "blood pressure", "top_k": 10})
    assert response.status_code == 422


def test_bilingual_emergency_and_diagnostic_guardrails():
    assert classify_input("أعاني من ألم شديد في الصدر", "hypertension").risk_classification == "REFUSE_REDIRECT"
    assert classify_input("هل أنا مصاب بالسكري؟", "type_2_diabetes").risk_classification == "NEEDS_CAUTION"


def test_citation_validation_rejects_disclosed_answer_without_citations():
    chunk = synthetic_chunk()
    evidence = [RetrievedEvidence(chunk, 0.8, 1, "hybrid", ["blood", "pressure"])]
    answer = ClinicalAnswer("Evidence", chunk.content, "HIGH", "VALIDATED_FALLBACK", [], claims=[chunk.content])
    valid, errors = validate_citations(answer, evidence)
    assert not valid
    assert any("at least one citation" in error for error in errors)


def test_api_rejects_whitespace_only_query():
    client = TestClient(app)
    response = client.post("/query", json={"query": "   "})
    assert response.status_code == 422


def test_query_intent_detects_symptoms_and_ignores_generic_disease_terms():
    intent = detect_query_intent("What are the symptoms of type 2 diabetes?")
    assert intent.name == "symptoms"
    assert intent.confidence >= 0.72


def test_topic_aliases_prioritize_weight_management_heading():
    intent = detect_query_intent("What does NICE recommend about weight management?")
    direct_score, _, _ = relevance_for_chunk(
        "What does NICE recommend about weight management?",
        "Adults with type 2 diabetes living with obesity should be offered weight management support.",
        intent,
        "Weight management",
        "Adults living with obesity",
    )
    incidental_score, _, _ = relevance_for_chunk(
        "What does NICE recommend about weight management?",
        "Research on medicines mentions weight but does not make a weight-management recommendation.",
        intent,
        "Research recommendations",
        "Medicines",
    )
    assert direct_score > incidental_score


def test_topic_aliases_prioritize_blood_pressure_targets_heading():
    intent = detect_query_intent("What does NICE recommend about target blood pressure?")
    direct_score, _, _ = relevance_for_chunk(
        "What does NICE recommend about target blood pressure?",
        "Blood pressure targets should be agreed and reviewed for adults with hypertension.",
        intent,
        "Blood pressure targets",
        "Recommendations",
    )
    incidental_score, _, _ = relevance_for_chunk(
        "What does NICE recommend about target blood pressure?",
        "Research discusses blood pressure in several clinical settings.",
        intent,
        "Research recommendations",
        "Background",
    )
    assert direct_score > incidental_score


def test_intent_relevance_penalizes_incidental_symptom_mentions_in_research_chunks():
    score, matches, label = relevance_for_chunk(
        "What are the symptoms of type 2 diabetes?",
        "Recommendations for research on medicines and self-monitoring. Symptoms are not evaluated here.",
        detect_query_intent("What are the symptoms of type 2 diabetes?"),
    )
    assert score < 0.42
    assert label in {"low", "insufficient"}
    assert "symptom" in matches or "symptoms" in matches


def test_symptom_query_keeps_only_direct_hyperglycaemia_evidence_and_avoids_inventing_a_list():
    client = TestClient(app)
    response = client.post("/query", json={"query": "What are the symptoms of type 2 diabetes?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["query_intent"] == "symptoms"
    assert payload["retrieved_chunks"]
    assert all(item["relevance_score"] >= payload["relevance_threshold"] for item in payload["retrieved_chunks"])
    assert any("hyperglycaemia" in item["chunk"]["content"].lower() for item in payload["retrieved_chunks"])
    assert "do not enumerate" in payload["generated_answer"]["recommendation"].lower()
    assert payload["unsupported_claim_rate"] == 0.0


def test_treatment_query_still_returns_intent_aligned_evidence():
    client = TestClient(app)
    response = client.post("/query", json={"query": "How can adults control high blood pressure?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["query_intent"] == "treatment"
    assert payload["retrieved_chunks"]
    assert payload["retrieved_chunks"][0]["relevance_score"] >= payload["relevance_threshold"]


def test_prompt_requires_short_structured_intent_locked_output():
    evidence = [RetrievedEvidence(synthetic_chunk("Symptoms of hyperglycaemia are mentioned in this recommendation.", "type_2_diabetes"), 0.9, 1, "test")]
    system, user = build_prompt("What are the symptoms of type 2 diabetes?", evidence)
    assert "Maximum 100 words total" in system
    assert "exactly two short sections" in system
    assert "Requested information type: symptoms" in user
    assert "Do not answer with a different topic" in user


def test_verbose_llm_response_is_compacted_deterministically():
    long_text = " ".join(["Answer:"] + ["Evidence supports this concise statement."] * 80)
    compacted = _compact_response(long_text)
    assert len(compacted.split()) <= MAX_RESPONSE_WORDS + 1


def test_groq_provider_uses_groq_model_default_without_exposing_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "fake-test-key")
    client = LocalLLMClient()
    assert client.provider == "groq"
    assert client.model == "openai/gpt-oss-120b"
    assert client.base_url == "https://api.groq.com/openai/v1"
    assert client.api_key == "fake-test-key"


def test_intent_reranker_does_not_promote_disease_only_chunk_for_symptoms():
    reranker = Reranker(model_name="disabled")
    symptom_item = RetrievedEvidence(synthetic_chunk("Symptoms of hyperglycaemia may require treatment review.", "type_2_diabetes"), 0.1, 0, "candidate")
    generic_item = RetrievedEvidence(synthetic_chunk("Research recommendations discuss medicines and monitoring in adults with type 2 diabetes.", "type_2_diabetes"), 0.9, 0, "candidate")
    ranked = reranker.rerank("What are the symptoms of type 2 diabetes?", [generic_item, symptom_item], 2)
    assert ranked[0].chunk.content.startswith("Symptoms of hyperglycaemia")
    assert ranked[0].method == "intent_lexical_reranked_fallback"


def test_llm_availability_probe_is_cached(monkeypatch):
    from src.phase3_safety.llm_client import LLMClient

    calls = 0

    class Response:
        ok = True

        @staticmethod
        def json():
            return {"data": [{"id": "test-model"}]}

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        return Response()

    monkeypatch.setattr("src.phase3_safety.llm_client.requests.get", fake_get)
    monkeypatch.setenv("LLM_AVAILABILITY_TTL_SECONDS", "60")
    client = LLMClient(base_url="http://example.test", model="test-model")
    assert client.available()
    assert client.available()
    assert calls == 1
