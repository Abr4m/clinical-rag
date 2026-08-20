# Production-Style Clinical RAG Architecture

## Design principles

The system is organized as a modular monolith with explicit phase boundaries. Each stage owns one responsibility, exposes typed inputs and outputs, and can be tested independently. The NICE PDFs remain the only clinical source corpus. The LLM is an evidence synthesizer and never becomes the source of truth.

## Phase 1 — Ingestion and traceability

```text
Official NICE PDF
  -> PDF extraction
  -> Page preservation
  -> Cleaning of extraction artifacts
  -> Section detection
  -> Subsection detection
  -> Recommendation detection
  -> Clinical-aware chunking
  -> Chunk metadata validation
  -> Manifest validation
  -> Deterministic chunk IDs
  -> JSONL corpus output
  -> Traceability report
```

### Phase 1 modules

| Responsibility | Module |
|---|---|
| Guideline registry and manifest validation | `src/phase1_ingestion/registry.py` |
| PDF extraction and page objects | `src/phase1_ingestion/pdf_extraction.py` |
| Header/footer and layout-artifact cleaning | `src/phase1_ingestion/cleaning.py` |
| Section, subsection, and recommendation detection | `src/phase1_ingestion/structure.py` |
| Clinical-aware 400–800 token chunking | `src/phase1_ingestion/chunking.py` |
| Chunk schema and metadata validation | `src/phase1_ingestion/metadata.py` |
| Deterministic IDs and source hashes | `src/phase1_ingestion/identifiers.py` |
| JSONL writer and corpus statistics | `src/phase1_ingestion/output.py` |
| End-to-end ingestion command | `src/phase1_ingestion/pipeline.py` |

The output is `data/processed/chunks.jsonl`, with one canonical chunk per line, and `data/processed/statistics.json`, which records pages, chunks, token ranges, model metadata, and validation results.

## Phase 2 — Embeddings, ChromaDB, retrieval, and evaluation

```text
Chunks
  -> Embeddings
  -> Persistent ChromaDB vector collection
  -> Semantic retrieval
  -> BM25 retrieval
  -> Hybrid retrieval
  -> Optional reranking
  -> Top-K experiments
  -> Evaluation dataset with gold evidence
  -> Precision@3/@5/@10
  -> Failure analysis
  -> Best retrieval configuration
```

### Phase 2 modules

| Responsibility | Module |
|---|---|
| Sentence-transformer embedding provider | `src/phase2_retrieval/embeddings.py` |
| ChromaDB persistent client and collection | `src/phase2_retrieval/chroma_store.py` |
| ChromaDB ingestion and upsert | `src/phase2_retrieval/index_builder.py` |
| Semantic vector search | `src/phase2_retrieval/semantic_retrieval.py` |
| BM25 keyword search | `src/phase2_retrieval/bm25_retrieval.py` |
| Hybrid score fusion | `src/phase2_retrieval/hybrid_retrieval.py` |
| Optional reranking | `src/phase2_retrieval/reranking.py` |
| Top-K experiment runner | `evaluation/core/retrieval_experiments.py` |
| Precision metrics | `evaluation/core/metrics.py` |
| Failure analysis | `evaluation/core/failure_analysis.py` |
| Dataset and gold-evidence definitions | `evaluation/core/dataset.py` |

The production embedding model is `BAAI/bge-m3`, which supports multilingual dense/sparse/multi-vector retrieval and long inputs. The production reranker is `BAAI/bge-reranker-v2-m3`, a multilingual cross-encoder. ChromaDB uses a local `PersistentClient`, so the vector store survives process restarts without requiring a separate server [1] [2].

## Phase 3 — Grounded generation and clinical safety

```text
User Query
  -> Input risk classification
  -> Disease/scope resolution
  -> Retrieval
  -> Retrieval confidence
  -> Evidence sufficiency
  -> Grounded LLM prompt
  -> Claim verification
  -> Citation validation
  -> Safety decision
  -> Answer OR refusal
```

### Phase 3 modules

| Responsibility | Module |
|---|---|
| Query and answer contracts | `src/phase3_safety/contracts.py` |
| Input risk classification | `src/phase3_safety/risk_classifier.py` |
| Retrieval confidence | `src/phase3_safety/confidence.py` |
| Evidence sufficiency | `src/phase3_safety/evidence_sufficiency.py` |
| Ollama/Qwen client | `src/phase3_safety/llm_client.py` |
| Evidence-only prompt construction | `src/phase3_safety/prompting.py` |
| Claim extraction and verification | `src/phase3_safety/claim_verification.py` |
| Citation validation | `src/phase3_safety/citation_validation.py` |
| Final safety decision | `src/phase3_safety/safety_decision.py` |
| End-to-end orchestration | `src/phase3_safety/rag_orchestrator.py` |

The recommended free local LLM is `qwen2.5:3b` through Ollama. Qwen2.5 supports Arabic and other languages, instruction following, structured outputs, and long context; the official Ollama distribution can be run locally with `ollama run qwen2.5:3b` [3] [4]. The client is optional: when Ollama is unavailable, the system uses the conservative evidence-only generator and reports that fallback explicitly.

## Phase 4 — Application, evaluation, and delivery

```text
Final React Application
  + Evidence Panel
  + Grounded Clinical Answers
  + Safe Refusals
  + Citation Validation
  + Evaluation Dashboard
  + Failure Analysis
  + End-to-End Tests
  + Documentation
  + Live Demo
```

### Phase 4 modules

| Responsibility | Module |
|---|---|
| React page composition | `frontend/client/src/pages/Home.tsx` |
| Evidence Panel rendering | `src/phase4_application/evidence_panel.py` |
| Answer and refusal rendering | `src/phase4_application/answer_panel.py` |
| Evaluation dashboard | `src/phase4_application/evaluation_dashboard.py` |
| API wiring | `src/api/main.py` and `src/api/service.py` |
| End-to-end evaluation | `evaluation/scripts/run_final_evaluation.py` |
| Test suite | `tests/` |
| Final reports and architecture | `docs/` |

## Traceability contract

```text
PDF hash
  -> page number
  -> section/subsection
  -> recommendation ID
  -> deterministic chunk ID
  -> ChromaDB document ID and metadata
  -> retrieved evidence rank and score
  -> generated claim
  -> citation
  -> final answer or refusal
```

No citation may refer to a chunk that is not present in the retrieved evidence list. If evidence is insufficient or validation fails, the answer is withheld.

## Local setup

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
PYTHONPATH=. python -m src.phase1_ingestion.pipeline
PYTHONPATH=. python -m src.phase2_retrieval.index_builder
PYTHONPATH=. python evaluation/scripts/run_evaluation.py
PYTHONPATH=. python evaluation/scripts/run_final_evaluation.py
pytest -q
pnpm dev (frontend) and uvicorn src.api.main:app (backend)
```

## References

[1]: https://huggingface.co/BAAI/bge-m3 "BAAI BGE-M3 model card"

[2]: https://huggingface.co/BAAI/bge-reranker-v2-m3 "BAAI BGE reranker v2 M3 model card"

[3]: https://docs.trychroma.com/docs/run-chroma/clients "ChromaDB clients and PersistentClient"

[3]: https://ollama.com/library/qwen2.5:3b "Ollama Qwen2.5 3B model"

[4]: https://qwen.readthedocs.io/en/latest/run_locally/ollama.html "Qwen documentation: running locally with Ollama"
