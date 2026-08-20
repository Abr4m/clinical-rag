from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from src.config.settings import INDEX_DIR, RESULTS_DIR
from src.indexing.retriever import ClinicalIndex
from src.phase2_retrieval.retrieval import RetrievalEngine
from src.evaluation_langchain import build_langchain_evaluation_runnable
from evaluation.core.langchain_metrics import evidence_metadata_integrity, precision_at_documents

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation" / "datasets" / "clinical_queries.jsonl"


def run() -> dict:
    engine = RetrievalEngine(index_path=INDEX_DIR / "clinical_index.json")
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    configs = [("semantic", False), ("bm25", False), ("hybrid", False), ("hybrid", True)]
    results: dict[str, dict[str, float | bool]] = {}
    failures: list[dict] = []
    for method, rerank in configs:
        key = method + ("_reranked" if rerank else "")
        values: dict[str, list[float]] = {"precision@3": [], "precision@5": [], "precision@10": []}
        metadata_ok = True
        for case in cases:
            runnable = build_langchain_evaluation_runnable(engine, method, 10, case["disease"], rerank)
            output = runnable.invoke(case["query"])
            documents = output["documents"]
            metadata_ok = metadata_ok and evidence_metadata_integrity(documents)
            for k in (3, 5, 10):
                values[f"precision@{k}"].append(precision_at_documents(documents, set(case["gold_chunk_ids"]), k))
            if case["gold_chunk_ids"] and precision_at_documents(documents, set(case["gold_chunk_ids"]), 5) == 0:
                failures.append({"method": key, "case_id": case["case_id"], "query": case["query"], "expected_evidence": case["gold_chunk_ids"], "retrieved_evidence": [doc.metadata.get("chunk_id") for doc in documents[:5]], "failure_type": case["type"], "framework": "langchain-core adapter"})
        results[key] = {metric: round(mean(scores), 4) for metric, scores in values.items()}
        results[key]["metadata_integrity"] = metadata_ok
    selected = max(results, key=lambda key: (results[key]["precision@5"], results[key]["precision@3"], results[key]["precision@10"]))
    report = {"framework": "langchain-core", "case_count": len(cases), "configs": results, "selected_configuration": selected, "failure_analysis": failures[:50], "note": "LangChain is an evaluation adapter; ChromaDB, BGE, safety, and citation validation remain project-owned."}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "langchain_evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
