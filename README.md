# NICE Clinical Evidence Observatory

An evidence-first clinical RAG workspace for the supplied official NICE guideline PDFs: **NG28 — Type 2 diabetes in adults: management** and **NG136 — Hypertension in adults: diagnosis and management**. The application is a hackathon and research prototype. It does **not** diagnose, prescribe, or replace clinician judgement.

> **Safety principle:** source evidence is retrieved and shown before a generated answer is revealed. Every answer is subject to evidence sufficiency, claim checks, and citation validation.

## 1. System architecture

```mermaid
flowchart LR
    PDF[NICE PDF corpus] --> P1
    subgraph P1[PHASE 1 — Ingestion and traceability]
      EX[PDF extraction] --> PG[Page preservation] --> CL[Cleaning]
      CL --> ST[Section + subsection detection] --> RC[Recommendation detection]
      RC --> CH[Clinical chunking] --> MT[Chunk metadata + deterministic IDs]
      MT --> JL[JSONL output + traceability report]
    end
    JL --> P2
    subgraph P2[PHASE 2 — Retrieval and evaluation]
      EM[BAAI/bge-m3 embeddings] --> VS[Persistent ChromaDB]
      JL --> BM[BM25]
      VS --> HY[Phrase-aware hybrid fusion]
      BM --> HY
      HY --> RR[BAAI/bge-reranker-v2-m3 when available]
      RR --> EV[Top-K experiments + precision metrics + failure analysis]
    end
    P2 --> P3
    subgraph P3[PHASE 3 — Grounding and safety]
      Q[User query] --> RISK[Risk classification]
      RISK --> RET[Retrieval + confidence]
      RET --> SUF[Evidence sufficiency]
      SUF --> GEN[Ollama Qwen or Groq grounded LLM]
      GEN --> CV[Claim verification + citation validation]
      CV --> DEC[Validated answer or safe refusal]
    end
    P3 --> API[FastAPI]
    API --> REACT[React + Vite + TypeScript + Tailwind]
```

The implemented traceability chain is:

> **PDF → page → section/subsection → recommendation → chunk → retrieved evidence → citation → validated answer or refusal**

## 2. Repository layout

| Path | Responsibility |
|---|---|
| `data/manifest.json` | Guideline registry, corpus identity, source metadata, and thresholds |
| `data/raw_pdfs/` | The supplied official NICE PDFs |
| `data/processed/chunks.jsonl` | Canonical page-aware chunks with full metadata |
| `data/index/chroma/` | Persistent ChromaDB collection |
| `src/phase1_ingestion/` | Registry validation, PDF extraction, cleaning, structure detection, chunking, metadata, IDs, JSONL output, and traceability |
| `src/phase2_retrieval/` | ChromaDB, BGE embeddings, BM25, phrase-aware hybrid fusion, reranking, and index building |
| `src/phase3_safety/` | Risk, confidence, evidence sufficiency, LLM client, prompting, claim verification, citations, and final safety decision |
| `src/api/` | FastAPI schemas, orchestration service, and REST endpoints |
| `src/evaluation_langchain.py` | LangChain Core adapter used for retrieval evaluation only |
| `evaluation/` | Dataset generation, retrieval experiments, LangChain evaluation, end-to-end evaluation, and saved reports |
| `tests/` | Unit, integration, API, ChromaDB, safety, LangChain, and Evidence Panel traceability tests |
| `../clinical-rag-frontend/` | Standalone React/Vite frontend project |

## 3. Backend API

The FastAPI API is defined in `src/api/main.py`. It returns structured Pydantic contracts from `src/api/schemas.py`.

| Endpoint | Purpose | Key response data |
|---|---|---|
| `GET /health` | Liveness and runtime configuration | vector store, active embedding profile, LLM provider/model, availability, indexed chunk count |
| `GET /metrics` | Saved evaluation artifacts | retrieval, end-to-end, and LangChain evaluation reports |
| `GET /demo-scenarios` | Safe, reproducible UI scenarios | query, disease, scenario title |
| `POST /query` | Evidence-first RAG request | actual chunks, scores, metadata, answer/refusal, citations, safety signals, latency |

### `POST /query` request

The public request contract is intentionally query-only. Disease classification, disease-specific metadata filtering, retrieval method, reranking, and context size are selected by the backend.

```json
{
  "query": "What are the NICE recommendations for measuring blood pressure in adults?"
}
```

### Important response fields

`detected_disease`, `classification_confidence`, and `selected_top_k` expose the backend routing decision for auditability. `retrieved_chunks` is the authoritative Evidence Panel payload. Each item includes rank, score, retrieval method, chunk ID, guideline, disease, section, subsection, recommendation ID, page range, and the original retrieved text. The backend does not create separate display-only evidence.

## 4. React frontend

The primary frontend is a separate **React 19 + Vite + TypeScript + Tailwind CSS** application in the sibling `../frontend` directory of this archive. Its `VITE` development proxy forwards browser calls from `/api/*` to FastAPI at `http://127.0.0.1:8000`, so it can run locally without changing backend CORS. For direct browser-to-API deployments, configure the comma-separated `CORS_ORIGINS` environment variable; the safe default allows only local Vite origins. The competition-ready workspace includes a medical landing page, visual AI workflow, single-field question experience, processing-state visualization, automatic disease identification, evidence/source cards, safety notice, supported-topic cards, real backend statistics, responsive layouts, and friendly out-of-domain handling.

| Component | Responsibility |
|---|---|
| `client/src/pages/Home.tsx` | Rail-and-canvas clinical review workspace, query form, system rail, scenario selection, evaluation dashboard |
| `client/src/components/EvidencePanel.tsx` | The core Evidence Panel; displays real retrieved chunks before the answer area |
| `client/src/components/AnswerSurface.tsx` | Evidence-review acknowledgment, grounded answer, safe refusal, and citation result display |
| `client/src/lib/api.ts` | Typed REST client for FastAPI |
| `client/src/types/clinical.ts` | TypeScript contracts mirroring FastAPI responses |
| `client/src/index.css` | Clinical Evidence Observatory design tokens, typography, color system, and motion rules |
| `vite.config.ts` | React build configuration and `/api` development proxy |

### Evidence Panel protocol

Before the answer can be revealed, the interface shows every retrieved chunk with:

| Field | Source |
|---|---|
| Rank and retrieval score | FastAPI `retrieved_chunks` item |
| Guideline and disease | Chunk metadata |
| Section and subsection | Page-aware structural metadata |
| Recommendation ID | Extracted NICE recommendation metadata when present |
| Page range and chunk ID | Traceability metadata |
| Retrieved text | The exact `chunk.content` from the retrieval response |

The user must acknowledge **“I have reviewed the retrieved evidence”** before the generated answer surface is disclosed.

## 5. Retrieval, BGE, reranking, and evaluation

### Production model configuration

```bash
export EMBEDDING_MODEL=BAAI/bge-m3
export RERANK_MODEL=BAAI/bge-reranker-v2-m3
export LLM_PROVIDER=groq            # or ollama
export LLM_API_URL=https://api.groq.com/openai/v1
export LLM_API_KEY=YOUR_GROQ_KEY
export LLM_MODEL=YOUR_CURRENT_GROQ_MODEL
```

For free local generation, use Ollama and Qwen:

```bash
ollama pull qwen2.5:7b-instruct
ollama serve
export LLM_PROVIDER=ollama
export LLM_API_URL=http://localhost:11434/v1
export LLM_MODEL=qwen2.5:7b-instruct
```

### Automatic routing and phrase-aware hybrid improvement

`src/phase3_safety/disease_classifier.py` classifies supported topics as hypertension, type_2_diabetes, unsupported, or ambiguous. It uses structured LLM output when a configured provider is available and a bilingual fuzzy lexical fallback otherwise. Supported classifications are used as Chroma/BM25 metadata filters; unsupported and low-confidence queries are refused without querying general LLM knowledge. The public API never exposes disease, top_k, retrieval method, or reranking controls.

The service currently uses an internal baseline policy that selects top 3 for concise questions and top 5 for multi-part questions. This policy is intentionally recorded in the response and should be compared against fixed top_k values by the evaluation runner before making a production claim.

### Phrase-aware hybrid improvement

`src/phase2_retrieval/retrieval.py` now retrieves a broad candidate pool, combines Chroma semantic ranks and BM25 with reciprocal-rank fusion, then adds transparent post-fusion signals for exact clinically meaningful query phrases, term coverage, and recommendation-bearing chunks. These signals and matched terms are visible in the retrieved evidence payload. This is a retrieval change, not a modification of the precision definition.

The lightweight validation benchmark uses `sentence-transformers/all-MiniLM-L6-v2` and a disabled BGE reranker because this sandbox cannot safely load the full BGE-M3 runtime. It is therefore **not a BGE production claim**.

| Validation configuration | Precision@3 | Precision@5 | Precision@10 |
|---|---:|---:|---:|
| Previous weighted hybrid baseline | 0.6310 | 0.6214 | 0.5679 |
| Phrase-aware hybrid validation | **0.7857** | **0.7429** | **0.6857** |

The score clears the requested `Precision@3 > 0.75` threshold for the documented sandbox proxy dataset. Before clinical deployment, the same experiment must be repeated with BGE-M3 + BGE reranker on a capable machine and with clinician-reviewed gold chunks. Do not use the proxy score as a clinical safety guarantee.

### Re-run retrieval evaluation

```bash
PYTHONPATH=. python evaluation/scripts/run_evaluation.py
PYTHONPATH=. python evaluation/scripts/run_langchain_evaluation.py
PYTHONPATH=. python evaluation/scripts/run_final_evaluation.py
```

The runner creates 28 cases spanning direct, multi-section, multi-chunk, ambiguous, out-of-scope, and insufficient-evidence questions. It records configuration results and failure analysis in `evaluation/results/retrieval_evaluation.json`.

## 6. Safety workflow

The system performs input risk classification, retrieval confidence, evidence sufficiency, grounded answer generation, unsupported-claim checking, citation validation, and a final safety decision. It prefers a refusal over an unsupported answer.

> **Safe refusal is preferred to unsupported medical advice.**

The deterministic citation validator remains outside LangChain and outside the LLM. LangChain Core is used only as an evaluation adapter that exposes returned chunks as `Document` objects and measures metadata integrity and Precision@K.

## 7. Local development

### Backend

```bash
cd clinical-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python -m src.phase1_ingestion.pipeline
PYTHONPATH=. python -m src.phase2_retrieval.index_builder
PYTHONPATH=. uvicorn src.api.main:app --reload --port 8000
```

### React frontend

```bash
cd ../frontend
pnpm install --frozen-lockfile
pnpm dev
```

Open the Vite URL shown in the terminal. The frontend sends `/api` requests through Vite to the FastAPI process on port 8000. Run a production static build with:

```bash
pnpm check
pnpm build
```

### Tests

```bash
cd clinical-rag
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 RERANK_MODEL=disabled PYTHONPATH=. pytest -q
```

## 8. Current limitations

The supplied NICE PDFs are text-extractable, but PDF layout and heuristic recommendation detection remain limitations. The current evaluation gold labels are corpus-derived proxies; clinician review is required for a credible production benchmark. The BGE production model and reranker are configured but were not benchmarked in this memory-constrained sandbox. The application must not be used for autonomous diagnosis, prescribing, emergency care, or individual treatment selection. Runtime LLM availability probes are short-lived cached, generated answers require retrieved citations, and the service reuses the embedding profile recorded by the persisted Chroma collection to prevent vector-dimension mismatches.

## References

[1]: https://www.nice.org.uk/guidance/ng28 "NICE NG28: Type 2 diabetes in adults: management"

[2]: https://www.nice.org.uk/guidance/ng136 "NICE NG136: Hypertension in adults: diagnosis and management"

[3]: https://huggingface.co/BAAI/bge-m3 "BAAI BGE-M3 model card"

[4]: https://huggingface.co/BAAI/bge-reranker-v2-m3 "BAAI BGE reranker v2 M3 model card"

[5]: https://docs.trychroma.com/docs/run-chroma/clients "ChromaDB PersistentClient"

[6]: https://console.groq.com/docs/openai "Groq OpenAI-compatible API"
