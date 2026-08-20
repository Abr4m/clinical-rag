from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=3, max_length=2000)

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if len(normalized) < 3:
            raise ValueError("Query must contain at least three non-whitespace characters.")
        return normalized


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    corpus: str
    vector_store: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    llm_available: bool
    indexed_chunks: int


class MetricsResponse(BaseModel):
    retrieval: dict[str, Any]
    final: dict[str, Any]
    langchain: dict[str, Any] | None = None


class QueryResponse(BaseModel):
    query: str
    detected_disease: str
    classification_confidence: float
    classification_method: str
    risk_classification: str
    retrieved_chunks: list[dict[str, Any]]
    retrieval_method: str
    selected_top_k: int
    vector_store: str
    llm_model: str
    llm_available: bool
    confidence: str
    generated_answer: dict[str, Any]
    citations: list[dict[str, Any]]
    safety_status: str
    refusal_reason: str | None
    citation_validation: dict[str, Any]
    unsupported_claim_rate: float
    unsupported_claims: list[str]
    latency_ms: float | None = None
