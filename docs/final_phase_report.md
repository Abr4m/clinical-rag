# Final Phase Report

## Scope completed

The attached repository was an empty architecture skeleton, so the final implementation filled the existing folders without introducing a new framework or service boundary. The completed system now supports the supplied NICE NG28 and NG136 PDFs as its actual source corpus, performs page-aware clinical chunking, indexes the resulting chunks, exposes retrieval and safety workflows through FastAPI, provides a React Evidence Panel, and generates reproducible evaluation artifacts.

## Files created or materially completed

| Area | Main files | Result |
|---|---|---|
| Registry and configuration | `data/manifest.json`, `src/config/settings.py` | Manifest is the source of truth; thresholds are configuration-driven |
| Ingestion | `src/ingestion/pipeline.py`, `src/ingestion/run_ingestion.py` | Page extraction, cleaning, structure detection, recommendation preservation, deterministic chunks |
| Retrieval | `src/indexing/retriever.py` | Semantic TF-IDF, BM25, hybrid fusion, metadata filtering, optional reranking |
| Safety | `src/safety/guardrails.py` | Risk classes, evidence sufficiency, retrieval confidence, safe refusal |
| Grounded generation | `src/generation/grounded.py` | Evidence-only structured answer synthesis with citations |
| Validation | `src/validation/citations.py` | Citation integrity and unsupported-claim checks |
| API | `src/api/main.py`, `src/api/service.py` | `GET /health`, `POST /query`, no safety bypass |
| UI | `frontend/client/src/pages/Home.tsx` | Disease selector, demo scenarios, Evidence Panel, answer, citations, dashboard |
| Evaluation | `evaluation/scripts/*.py`, `evaluation/results/*` | Retrieval experiments, failure analysis, end-to-end metrics |
| Documentation | `README.md`, `docs/architecture.mmd`, `docs/architecture.png` | Architecture, setup, safety, evaluation, limitations, references |
| Tests | `tests/test_pipeline.py` | Unit and integration coverage across the completed flow |

## Corpus and chunk statistics

| Statistic | Measured result |
|---|---:|
| Registered guidelines | 2 |
| NG28 source pages | 131 |
| NG136 source pages | 52 |
| Processed chunks | 74 |
| NG28 chunks | 47 |
| NG136 chunks | 27 |
| Minimum chunk token count | 70 |
| Maximum chunk token count | 794 |
| Mean chunk token count | 582.47 |
| Processed corpus | `data/processed/chunks.jsonl` |
| Statistics file | `data/processed/statistics.json` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding mode | `sentence-transformer` |
| Embedding dimension | 384 |

The lower token-count chunks are structurally bounded excerpts near section or recommendation boundaries. Larger chunks remain below the configured 800-token upper bound. Recommendation identifiers and original page ranges are retained whenever reliably extractable.

## Retrieval results

The reproducible evaluation contains 28 cases. The selected configuration is **BM25**, because it achieved the strongest measured Precision@5 among the tested configurations.

| Configuration | Precision@3 | Precision@5 | Precision@10 |
|---|---:|---:|---:|
| Semantic embeddings | 0.1190 | 0.1000 | 0.0893 |
| BM25 | 0.1548 | 0.1643 | 0.1214 |
| Hybrid | 0.1786 | 0.1429 | 0.1071 |
| Hybrid + reranking | 0.1786 | 0.1500 | 0.1107 |

Failure records include the query, expected evidence, retrieved evidence, failure type, root cause, experiment, and result field in `evaluation/results/retrieval_evaluation.json`.

## Final application metrics

The final end-to-end runner executed the success, complex multi-step, and safe-refusal scenarios against the real persisted index.

| Metric | Result |
|---|---:|
| Citation accuracy | 1.0000 |
| Citation correctness | 1.0000 |
| Unsupported claim rate | 0.0000 |
| Faithfulness / grounding | 1.0000 |
| Refusal accuracy | 1.0000 |
| Citations checked | 10 |

The values above are outputs of `evaluation/scripts/run_final_evaluation.py`; they are stored in `evaluation/results/final_evaluation.json` and are not manually injected into the UI.

## Test and smoke results

The final verification run after the embedding upgrade completed with **10 passed tests**; the remaining warnings are dependency and model-library compatibility notices from the installed FastAPI/HTTPX test-client stack. Syntax compilation succeeded for `src`, `app`, and `evaluation`. The React development server started successfully on port 8501. The API imported successfully and loaded 74 indexed chunks.

The three live demo scenarios behaved as follows:

| Case | Expected | Observed |
|---|---|---|
| A — Success | Grounded answer | `ALLOWED`, `VALIDATED`, 5 retrieved chunks, 5 citations |
| B — Complex multi-step | Structured multi-evidence answer | `ALLOWED`, `VALIDATED`, 5 retrieved chunks, 5 citations |
| C — Safe refusal | Refusal | `REFUSE_REDIRECT`, `REFUSED`, no retrieved evidence, corpus-scope refusal reason |

## Known limitations

The repository began as a zero-content skeleton, so no earlier implementation could be preserved beyond its directory layout and entry-point names. Recommendation and heading detection are heuristic because PDF layout extraction is not a semantic parser. The semantic retrieval path now uses the local `sentence-transformers/all-MiniLM-L6-v2` model with 384-dimensional normalized vectors. If the dependency or model download is unavailable, the provider records `tfidf-fallback` explicitly. The grounded generator remains deliberately deterministic and evidence-only rather than an external chat-model call, providing a conservative safety baseline and a stable integration point for a future model adapter. The retrieval gold references are reproducible benchmark references generated from the processed corpus and should be expanded with clinician-reviewed evidence annotations before any production use.

## References

[1]: https://www.nice.org.uk/guidance/ng28 "NICE NG28: Type 2 diabetes in adults: management"

[2]: https://www.nice.org.uk/guidance/ng136 "NICE NG136: Hypertension in adults: diagnosis and management"

[3]: https://www.nice.org.uk/about/who-we-are "NICE: Who we are and what we do"
