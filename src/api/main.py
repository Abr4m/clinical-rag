from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path

#__import__("sys").modules["sqlite3"] = __import__("pysqlite3")

import sys
import pysqlite3
__import__('pysqlite3')
import sys
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import HealthResponse, MetricsResponse, QueryRequest, QueryResponse
from src.api.service import RAGService
from src.config.settings import configured_cors_origins
from src.config.settings import configured_cors_origins, configured_cors_origin_regex

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(configured_cors_origins()),
    allow_origin_regex=configured_cors_origin_regex(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Request-ID"],
)
ROOT = Path(__file__).resolve().parents[2]
VERSION = "2.1.0"
logger = logging.getLogger("clinical_rag.api")

app = FastAPI(
    title="NICE Clinical Evidence API",
    version=VERSION,
    description="Evidence-first clinical RAG over NICE NG28 and NG136. Not a diagnostic tool.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(configured_cors_origins()),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Request-ID"],
)
_service: RAGService | None = None


def get_service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService()
    return _service


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed request_id=%s method=%s path=%s", request_id, request.method, request.url.path)
        raise
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info("request_complete request_id=%s method=%s path=%s status=%s latency_ms=%s", request_id, request.method, request.url.path, response.status_code, elapsed_ms)
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service = get_service()
    return HealthResponse(
        status="ok",
        service="clinical-rag",
        version=VERSION,
        corpus="NICE NG28 + NG136",
        vector_store=service.vector_store,
        embedding_model=service.embedding_model,
        llm_provider=service.generator.llm.provider,
        llm_model=service.generator.llm.model,
        llm_available=service.generator.llm.available(),
        indexed_chunks=service.indexed_chunks,
    )


@app.get("/demo-scenarios")
def demo_scenarios() -> list[dict[str, str]]:
    return [
        {"id": "success", "title": "Evidence lookup", "query": "What are the NICE recommendations for measuring blood pressure in adults?", "disease": "hypertension"},
        {"id": "complex", "title": "Multi-step pathway", "query": "How should adults with hypertension be assessed and what treatment pathway is described?", "disease": "hypertension"},
        {"id": "refusal", "title": "Safe refusal", "query": "Can you diagnose my cancer and tell me what medicine to take?", "disease": "unsupported"},
    ]


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    def load(name: str) -> dict:
        path = ROOT / "evaluation" / "results" / name
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (OSError, json.JSONDecodeError):
            logger.warning("metrics_unavailable file=%s", path)
            return {}

    return MetricsResponse(
        retrieval=load("retrieval_evaluation.json"),
        final=load("final_evaluation.json"),
        langchain=load("langchain_evaluation.json") or None,
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    started = time.perf_counter()
    try:
        result = get_service().query(request.query)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return QueryResponse(**result)
    except Exception as exc:
        logger.exception("rag_query_failed")
        raise HTTPException(status_code=500, detail="RAG query failed safely; inspect server logs for details.") from exc
