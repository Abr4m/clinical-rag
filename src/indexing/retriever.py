from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from src.indexing.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingProvider
from src.models import Chunk, RetrievedEvidence

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOPWORDS = {"the", "and", "or", "of", "to", "in", "for", "a", "an", "is", "are", "with", "on", "as", "by", "from", "at", "be", "this", "that", "it", "should", "can", "if", "may", "use", "adults"}


def tokenize(text: str) -> list[str]:
    return [term for term in TOKEN_RE.findall(text.lower()) if term not in STOPWORDS and len(term) > 1]


class ClinicalIndex:
    def __init__(self, chunks: list[Chunk], embedding_model: str = DEFAULT_EMBEDDING_MODEL, allow_embedding_fallback: bool = True, cached_embeddings: list[list[float]] | None = None):
        if not chunks:
            raise ValueError("Cannot index an empty chunk set")
        self.chunks = chunks
        self.documents = [tokenize(chunk.content) for chunk in chunks]
        self.doc_freq: Counter[str] = Counter()
        for tokens in self.documents:
            self.doc_freq.update(set(tokens))
        self.avgdl = sum(len(tokens) for tokens in self.documents) / len(self.documents)
        self._tfidf_vectors = [self._vector(tokens) for tokens in self.documents]
        self._norms = [math.sqrt(sum(value * value for value in vector.values())) for vector in self._tfidf_vectors]
        self.embedding_model = embedding_model
        self.embedding_provider = EmbeddingProvider(embedding_model, allow_fallback=allow_embedding_fallback)
        self.embedding_mode = self.embedding_provider.mode
        self._embedding_vectors = cached_embeddings or self.embedding_provider.encode([chunk.content for chunk in chunks])

    def _idf(self, term: str) -> float:
        return math.log((1 + len(self.documents)) / (1 + self.doc_freq.get(term, 0))) + 1.0

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        length = max(1, len(tokens))
        return {term: (count / length) * self._idf(term) for term, count in counts.items()}

    def _metadata_ok(self, chunk: Chunk, disease: str | None, guideline_id: str | None) -> bool:
        return (not disease or chunk.disease == disease) and (not guideline_id or chunk.guideline_id == guideline_id)

    def semantic(self, query: str, top_k: int = 5, disease: str | None = None, guideline_id: str | None = None) -> list[RetrievedEvidence]:
        scored: list[tuple[float, int, list[str]]] = []
        query_terms = set(tokenize(query))
        if self.embedding_mode == "sentence-transformer":
            query_vector = self.embedding_provider.encode([query])[0]
            for index, (chunk, vector) in enumerate(zip(self.chunks, self._embedding_vectors)):
                if not self._metadata_ok(chunk, disease, guideline_id):
                    continue
                score = sum(left * right for left, right in zip(query_vector, vector))
                matched = sorted(query_terms & set(tokenize(chunk.content)))
                scored.append((score, index, matched))
        else:
            qvector = self._vector(tokenize(query))
            qnorm = math.sqrt(sum(value * value for value in qvector.values())) or 1.0
            for index, (chunk, vector, norm) in enumerate(zip(self.chunks, self._tfidf_vectors, self._norms)):
                if not self._metadata_ok(chunk, disease, guideline_id):
                    continue
                score = sum(qvalue * vector.get(term, 0.0) for term, qvalue in qvector.items()) / (qnorm * (norm or 1.0))
                scored.append((score, index, sorted(query_terms & set(vector))))
        scored.sort(key=lambda item: (-item[0], self.chunks[item[1]].chunk_id))
        return [RetrievedEvidence(self.chunks[index], score, rank, "semantic_embeddings" if self.embedding_mode == "sentence-transformer" else "semantic_tfidf", terms) for rank, (score, index, terms) in enumerate(scored[:top_k], 1)]

    def bm25(self, query: str, top_k: int = 5, disease: str | None = None, guideline_id: str | None = None, k1: float = 1.5, b: float = 0.75) -> list[RetrievedEvidence]:
        qterms = tokenize(query)
        scored: list[tuple[float, int, list[str]]] = []
        for index, (chunk, tokens) in enumerate(zip(self.chunks, self.documents)):
            if not self._metadata_ok(chunk, disease, guideline_id):
                continue
            counts = Counter(tokens)
            score = 0.0
            matched: list[str] = []
            for term in set(qterms):
                if not counts.get(term):
                    continue
                matched.append(term)
                idf = math.log(1 + (len(self.documents) - self.doc_freq.get(term, 0) + 0.5) / (self.doc_freq.get(term, 0) + 0.5))
                denom = counts[term] + k1 * (1 - b + b * len(tokens) / max(self.avgdl, 1))
                score += idf * counts[term] * (k1 + 1) / denom
            scored.append((score, index, sorted(matched)))
        scored.sort(key=lambda item: (-item[0], self.chunks[item[1]].chunk_id))
        return [RetrievedEvidence(self.chunks[index], score, rank, "bm25", terms) for rank, (score, index, terms) in enumerate(scored[:top_k], 1)]

    def hybrid(self, query: str, top_k: int = 5, disease: str | None = None, guideline_id: str | None = None, rerank: bool = False) -> list[RetrievedEvidence]:
        semantic = self.semantic(query, top_k=max(top_k * 3, 10), disease=disease, guideline_id=guideline_id)
        bm25 = self.bm25(query, top_k=max(top_k * 3, 10), disease=disease, guideline_id=guideline_id)
        fused: dict[str, RetrievedEvidence] = {}
        for evidence in semantic:
            fused.setdefault(evidence.chunk.chunk_id, RetrievedEvidence(evidence.chunk, 0.0, 0, "hybrid", evidence.matched_terms))
            fused[evidence.chunk.chunk_id].score += 0.55 / (20 + evidence.rank)
        for evidence in bm25:
            fused.setdefault(evidence.chunk.chunk_id, RetrievedEvidence(evidence.chunk, 0.0, 0, "hybrid", evidence.matched_terms))
            fused[evidence.chunk.chunk_id].score += 0.45 / (20 + evidence.rank)
            fused[evidence.chunk.chunk_id].matched_terms = sorted(set(fused[evidence.chunk.chunk_id].matched_terms) | set(evidence.matched_terms))
        ranked = list(fused.values())
        if rerank:
            query_terms = set(tokenize(query))
            ranked.sort(key=lambda evidence: (len(query_terms & set(tokenize(evidence.chunk.content))), evidence.score, -len(evidence.chunk.content)), reverse=True)
        else:
            ranked.sort(key=lambda evidence: (-evidence.score, evidence.chunk.chunk_id))
        for rank, evidence in enumerate(ranked[:top_k], 1):
            evidence.rank = rank
            evidence.method = "hybrid_reranked" if rerank else "hybrid"
        return ranked[:top_k]

    def search(self, query: str, method: str = "hybrid", top_k: int = 5, disease: str | None = None, guideline_id: str | None = None, rerank: bool = False) -> list[RetrievedEvidence]:
        if method == "semantic":
            return self.semantic(query, top_k, disease, guideline_id)
        if method == "bm25":
            return self.bm25(query, top_k, disease, guideline_id)
        if method == "hybrid":
            return self.hybrid(query, top_k, disease, guideline_id, rerank)
        raise ValueError(f"Unknown retrieval method: {method}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedding_model": self.embedding_model,
            "embedding_mode": self.embedding_mode,
            "embedding_dimension": self.embedding_provider.dimension,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "document_embeddings": self._embedding_vectors if self.embedding_mode == "sentence-transformer" else None,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ClinicalIndex":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return cls([Chunk.from_dict(item) for item in data])
        return cls([Chunk.from_dict(item) for item in data["chunks"]], embedding_model=data.get("embedding_model", DEFAULT_EMBEDDING_MODEL), cached_embeddings=data.get("document_embeddings"))
