# Reorganized Architecture and Model Upgrade Report

## Completed scope

The project has been reorganized into explicit production-style phase packages. The source corpus remains the supplied NICE NG28 and NG136 PDFs. The production retrieval configuration uses BAAI/bge-m3 embeddings, BAAI/bge-reranker-v2-m3 reranking, and a persistent ChromaDB collection. The generation layer supports Qwen2.5 through Ollama or Groq and retains a deterministic NICE-evidence fallback when the selected LLM is unavailable.

## Phase-oriented module map

| Phase | Package and responsibilities |
|---|---|
| Phase 1 | `src/phase1_ingestion/registry.py`, `pdf_extraction.py`, `cleaning.py`, `structure.py`, `chunking.py`, `metadata.py`, `identifiers.py`, `output.py`, `pipeline.py` |
| Phase 2 | `src/phase2_retrieval/chroma_store.py`, `index_builder.py`, `retrieval.py`, plus `src/indexing/embeddings.py` and `src/indexing/retriever.py` for compatibility and BM25 |
| Phase 3 | `src/phase3_safety/risk_classifier.py`, `confidence.py`, `evidence_sufficiency.py`, `prompting.py`, `llm_client.py`, `generator.py`, `validation.py` |
| Phase 4 | `frontend/client/src/pages/Home.tsx`, `evidence_panel.py`, `views.py`, `frontend/client/src/pages/Home.tsx`, `evaluation/`, `tests/`, and `docs/` |

## Active models and stores

| Component | Configuration | Observed status |
|---|---|---|
| Production embeddings | `BAAI/bge-m3` | Configured; full benchmark requires a capable machine |
| Production reranker | `BAAI/bge-reranker-v2-m3` | Configured; full benchmark requires a capable machine |
| Sandbox validation embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Used only for lightweight validation |
| Vector store | ChromaDB collection `nice_clinical_guidelines` | Persistent local collection; 74 chunks |
| LLM provider | Ollama Qwen2.5 or Groq | Adapter implemented; Ollama unavailable in sandbox, fallback used during this run |
| Generation fallback | Deterministic NICE-evidence synthesis | Active and validated when Ollama is unavailable |

BGE-M3 supports multilingual dense, sparse, and multi-vector retrieval, and its model documentation recommends hybrid retrieval followed by reranking [1]. BGE-reranker-v2-m3 scores query-passage pairs directly as a multilingual cross-encoder [2]. ChromaDB’s persistent client stores and reloads its collection on disk [3]. Groq exposes an OpenAI-compatible API and Ollama provides the local provider option [4] [5].

## Evaluation and configuration selection

The evaluation runner used 28 reproducible cases and compared semantic retrieval, BM25, six weighted hybrid configurations, and six weighted reranked hybrid configurations. The selected configuration was chosen programmatically by highest Precision@5, with Precision@3 and Precision@10 as tie-breakers.

| Selected configuration | Precision@3 | Precision@5 | Precision@10 |
|---|---:|---:|---:|
| `hybrid_w0.60` — lightweight sandbox validation | 0.6310 | 0.6214 | 0.5679 |

This is the highest measured configuration in the lightweight sandbox validation run under the documented corpus-derived gold-evidence proxy. It is not a BGE production benchmark and is not a clinical-quality guarantee. The full comparison and failure records are in `evaluation/results/retrieval_evaluation.json`.

## End-to-end safety results

| Metric | Measured result |
|---|---:|
| Citation accuracy | 1.0000 |
| Citation correctness | 1.0000 |
| Unsupported claim rate | 0.0000 |
| Faithfulness / grounding | 1.0000 |
| Refusal accuracy | 1.0000 |
| Test suite | 12 passed |

The successful demo cases returned five retrieved evidence chunks and five validated citations each. The out-of-scope diagnostic case produced a safe refusal with no generated clinical answer.

## Running the free local LLM

Install Ollama, then run:

```bash
ollama pull qwen2.5:3b
ollama run qwen2.5:3b
```

Set optional configuration in `.env` or the shell:

```bash
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=qwen2.5:3b
```

Then run the application:

```bash
pnpm dev (frontend) and uvicorn src.api.main:app (backend)
```

The UI displays the active vector store, LLM model, and whether Ollama was available. If unavailable, the system remains safe and uses `VALIDATED_FALLBACK` rather than fabricating an answer.

## Known limitations

The evaluation gold evidence is reproducible and corpus-derived but not yet clinician-reviewed. The sandbox validation embedding model is general-purpose; the production configuration is BGE-M3 plus BGE reranking and must be benchmarked on a machine with sufficient memory. Qwen2.5 requires Ollama or a configured Groq endpoint; the fallback exists for deterministic demos and CI. The project is a research/hackathon prototype and must not be used for autonomous clinical decisions.

## References

[1]: https://huggingface.co/BAAI/bge-m3 "BAAI BGE-M3 model card"

[2]: https://huggingface.co/BAAI/bge-reranker-v2-m3 "BAAI BGE reranker v2 M3 model card"

[3]: https://docs.trychroma.com/docs/run-chroma/clients "ChromaDB clients and PersistentClient"

[4]: https://console.groq.com/docs/openai "Groq OpenAI-compatible API"

[5]: https://ollama.com/library/qwen2.5:3b "Ollama Qwen2.5 3B model"


## Professional frontend and backend update

The backend now exposes typed contracts through FastAPI. The main endpoints are `GET /health`, `GET /metrics`, `GET /demo-scenarios`, and `POST /query`. Health responses report the active vector store, embedding model, LLM provider/model, availability, and indexed chunk count. Query responses include latency, risk classification, evidence, citations, confidence, safety status, unsupported-claim rate, and refusal reason.

The React frontend is now an English evidence-first workspace with a navy/teal clinical visual system, sidebar query controls, hybrid/semantic/BM25 strategy selection, reranking toggle, scenario loader, metric cards, Evidence Panel tabs, grounded answer tab, safety and traceability tab, and measured evaluation dashboard. The evidence is visually separated from the generated answer so reviewers can inspect the source before reading the synthesis.

The frontend is intentionally conservative: it displays `VALIDATED_FALLBACK` when no configured LLM is reachable and never presents a generated answer without its source evidence and safety status.
