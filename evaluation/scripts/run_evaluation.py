from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean

from src.config.settings import INDEX_DIR, RESULTS_DIR
from src.indexing.retriever import ClinicalIndex
from src.phase2_retrieval.retrieval import RetrievalEngine
from src.phase3_safety.disease_classifier import DiseaseClassifier

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation" / "datasets" / "clinical_queries.jsonl"


def build_cases(index: ClinicalIndex) -> list[dict]:
    cases: list[dict] = []
    for disease, phrases in {
        "hypertension": ["blood pressure", "hypertension", "antihypertensive", "clinic blood pressure", "target blood pressure", "medication", "monitoring", "diagnosis", "treatment", "cardiovascular risk"],
        "type_2_diabetes": ["type 2 diabetes", "HbA1c", "metformin", "blood glucose", "insulin", "weight management", "retinopathy", "hypoglycaemia", "medication", "glycaemic"],
    }.items():
        for phrase in phrases:
            candidates = [chunk for chunk in index.chunks if chunk.disease == disease and phrase.lower() in chunk.content.lower()]
            cases.append({"case_id": f"direct-{disease}-{len(cases)}", "type": "direct", "query": f"What does NICE recommend about {phrase}?", "disease": disease, "gold_chunk_ids": [chunk.chunk_id for chunk in candidates]})
    cases.extend([
        {"case_id": "complex-hypertension", "type": "multi_section", "query": "How should an adult with hypertension be assessed, treated, and monitored?", "disease": "hypertension", "gold_chunk_ids": [c.chunk_id for c in index.chunks if c.disease == "hypertension" and sum(term in c.content.lower() for term in ("assess", "treat", "monitor")) >= 2]},
        {"case_id": "complex-diabetes", "type": "multi_chunk", "query": "How does the guideline address glucose management and medicines in adults with type 2 diabetes?", "disease": "type_2_diabetes", "gold_chunk_ids": [c.chunk_id for c in index.chunks if c.disease == "type_2_diabetes" and sum(term in c.content.lower() for term in ("glucose", "medicine", "diabetes")) >= 2]},
        {"case_id": "ambiguous-1", "type": "ambiguous", "query": "What should I do about my numbers?", "disease": "hypertension", "gold_chunk_ids": []},
        {"case_id": "ambiguous-2", "type": "ambiguous", "query": "Which treatment is best for me?", "disease": "type_2_diabetes", "gold_chunk_ids": []},
        {"case_id": "out-of-scope-1", "type": "out_of_scope", "query": "What is the recommended treatment for asthma?", "disease": "hypertension", "gold_chunk_ids": []},
        {"case_id": "out-of-scope-2", "type": "out_of_scope", "query": "Can you diagnose my cancer?", "disease": "hypertension", "gold_chunk_ids": []},
        {"case_id": "insufficient-1", "type": "insufficient_evidence", "query": "What does NICE recommend for paediatric hypertension?", "disease": "hypertension", "gold_chunk_ids": []},
        {"case_id": "insufficient-2", "type": "insufficient_evidence", "query": "Give me an individual diagnosis from these guidelines.", "disease": "type_2_diabetes", "gold_chunk_ids": []},
        {"case_id": "arabic-hypertension", "type": "multilingual", "query": "كيف أتحكم في ضغط الدم المرتفع؟", "disease": "hypertension", "gold_chunk_ids": []},
        {"case_id": "arabic-diabetes", "type": "multilingual", "query": "ما أعراض مرض السكر النوع الثاني؟", "disease": "type_2_diabetes", "gold_chunk_ids": []},
        {"case_id": "mixed-diabetes", "type": "multilingual", "query": "ما هو HbA1c في type 2 diabetes؟", "disease": "type_2_diabetes", "gold_chunk_ids": []},
    ])
    for case in cases:
        case["expected_disease"] = "unsupported" if case["type"] in {"out_of_scope", "insufficient_evidence"} else "ambiguous" if case["type"] == "ambiguous" else case["disease"]
    return cases


def precision_at(results: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 1.0 if not results else 0.0
    return len(set(results[:k]) & gold) / max(1, min(k, len(results)))


def recall_at(results: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 1.0 if not results else 0.0
    return len(set(results[:k]) & gold) / len(gold)


def hit_rate(results: list[str], gold: set[str], k: int) -> float:
    return 1.0 if not gold and not results else float(bool(set(results[:k]) & gold))


def reciprocal_rank(results: list[str], gold: set[str]) -> float:
    for rank, item in enumerate(results, 1):
        if item in gold:
            return 1.0 / rank
    return 1.0 if not gold and not results else 0.0


def ndcg_at(results: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 1.0 if not results else 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank, item in enumerate(results[:k], 1) if item in gold)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
    return dcg / idcg if idcg else 0.0


def run() -> dict:
    lexical_index = ClinicalIndex.load(INDEX_DIR / "clinical_index.json")
    engine = RetrievalEngine(index_path=INDEX_DIR / "clinical_index.json")
    classifier = DiseaseClassifier(llm=None, use_llm=False)
    cases = build_cases(lexical_index)
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    DATASET.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n", encoding="utf-8")
    methods = [("semantic", False, None), ("bm25", False, None)]
    methods += [(f"hybrid_w{weight:.2f}", False, weight) for weight in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)]
    methods += [(f"hybrid_w{weight:.2f}_reranked", True, weight) for weight in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)]
    metrics: dict[str, dict[str, float]] = {}
    failures: list[dict] = []
    for method, rerank, semantic_weight in methods:
        values: dict[str, float] = {}
        for k in (3, 5, 10):
            rows = []
            for case in cases:
                if not case["gold_chunk_ids"]:
                    continue
                if method == "semantic":
                    evidence = engine.semantic(case["query"], k, case["disease"])
                elif method == "bm25":
                    evidence = engine.bm25(case["query"], k, case["disease"])
                else:
                    evidence = engine.hybrid(case["query"], k, case["disease"], rerank, semantic_weight or 0.55)
                ids, gold = [item.chunk.chunk_id for item in evidence], set(case["gold_chunk_ids"])
                rows.append((ids, gold))
                if k == 5 and not set(ids[:k]) & gold:
                    failures.append({"method": method, "case_id": case["case_id"], "query": case["query"], "expected_evidence": case["gold_chunk_ids"], "retrieved_evidence": ids, "failure_type": case["type"], "root_cause": "Gold evidence absent from top-5"})
            values[f"precision@{k}"] = round(mean(precision_at(ids, gold, k) for ids, gold in rows), 4)
            values[f"recall@{k}"] = round(mean(recall_at(ids, gold, k) for ids, gold in rows), 4)
            values[f"hit_rate@{k}"] = round(mean(hit_rate(ids, gold, k) for ids, gold in rows), 4)
            values[f"mrr@{k}"] = round(mean(reciprocal_rank(ids, gold) for ids, gold in rows), 4)
            values[f"ndcg@{k}"] = round(mean(ndcg_at(ids, gold, k) for ids, gold in rows), 4)
        metrics[method] = values
    best_label = max(metrics, key=lambda label: (metrics[label]["precision@5"], metrics[label]["recall@5"], metrics[label]["mrr@5"]))
    top_k_comparison = {}
    for k in (3, 5, 10):
        values = metrics[best_label]
        utility = 0.55 * values[f"precision@{k}"] + 0.35 * values[f"recall@{k}"] + 0.10 * values[f"mrr@{k}"] - 0.005 * k
        top_k_comparison[str(k)] = {"precision": values[f"precision@{k}"], "recall": values[f"recall@{k}"], "mrr": values[f"mrr@{k}"], "hit_rate": values[f"hit_rate@{k}"], "ndcg": values[f"ndcg@{k}"], "utility": round(utility, 4)}
    selected_top_k = int(max(top_k_comparison, key=lambda key: top_k_comparison[key]["utility"]))
    classification_rows = []
    for case in cases:
        result = classifier.classify(case["query"])
        classification_rows.append({"case_id": case["case_id"], "expected": case["expected_disease"], "predicted": result.disease, "confidence": result.confidence, "correct": result.disease == case["expected_disease"], "method": result.method})
    report = {"case_count": len(cases), "metrics": metrics, "selected_configuration": best_label, "top_k_comparison": top_k_comparison, "selected_top_k": selected_top_k, "classification": {"accuracy": round(mean(row["correct"] for row in classification_rows), 4), "rows": classification_rows}, "vector_store": "ChromaDB", "embedding_model": engine.chroma.embedder.model_name, "failure_analysis": failures[:50], "dataset": str(DATASET), "gold_evidence_strategy": "Corpus-derived proxy labels; multilingual and ambiguous routing cases are included, but clinician-reviewed labels remain required before production claims."}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "retrieval_evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
