from __future__ import annotations

import re
from pathlib import Path

from src.indexing.retriever import ClinicalIndex
from src.models import RetrievedEvidence
from src.phase2_retrieval.chroma_store import ChromaStore
from src.phase2_retrieval.query_intent import (
    apply_intent_relevance,
    detect_query_intent,
    expand_query,
    normalize,
    stem,
    tokens,
)
from src.phase2_retrieval.reranking import Reranker


_STOPWORDS = {
    "a", "an", "and", "about", "adult", "adults", "are", "be", "can", "does", "for", "give", "guideline",
    "how", "i", "in", "is", "me", "my", "nice", "of", "recommend", "recommendation", "should", "the", "to", "what", "with",
}
_GENERIC_TERMS = {"type", "2", "diabet", "diabetes", "diabetic", "adult", "adults"}


def _query_signals(query: str) -> tuple[list[str], list[str]]:
    """Extract transparent phrase and content signals for lexical precision."""
    normalized = normalize(query)
    raw_terms = [stem(token) for token in re.findall(r"[\w]+", normalized, flags=re.UNICODE)]
    terms = [term for term in raw_terms if term not in _STOPWORDS and len(term) > 2]
    phrases: list[str] = []
    for width in (4, 3, 2):
        for start in range(max(0, len(terms) - width + 1)):
            phrase = " ".join(terms[start : start + width])
            if phrase and phrase not in phrases:
                phrases.append(phrase)
    return phrases, terms


class RetrievalEngine:
    """Chroma semantic + BM25 retrieval with multi-query RRF and intent calibration."""

    def __init__(self, index_path: Path | None = None):
        self.chroma = ChromaStore()
        self.reranker = Reranker()
        self.legacy_index = ClinicalIndex.load(index_path) if index_path and index_path.exists() else None

    def semantic(self, query: str, top_k: int = 5, disease: str | None = None) -> list[RetrievedEvidence]:
        return self.chroma.query(query, top_k, disease)

    def bm25(self, query: str, top_k: int = 5, disease: str | None = None) -> list[RetrievedEvidence]:
        if self.legacy_index is None:
            raise RuntimeError("BM25 requires the persisted lexical index")
        return self.legacy_index.bm25(query, top_k=top_k, disease=disease)

    @staticmethod
    def _content_signals(evidence: RetrievedEvidence, phrases: list[str], query_terms: list[str]) -> tuple[float, list[str]]:
        content = normalize(evidence.chunk.content)
        content_terms = {stem(token) for token in re.findall(r"[\w]+", content, flags=re.UNICODE)}
        matched_phrases = [phrase for phrase in phrases if phrase in content]
        matched_terms = [term for term in query_terms if term not in _GENERIC_TERMS and term in content_terms]
        phrase_boost = min(0.18, 0.06 * len(matched_phrases))
        coverage = len(set(matched_terms)) / max(1, len(set(term for term in query_terms if term not in _GENERIC_TERMS)))
        recommendation_boost = 0.015 if evidence.chunk.recommendation_id and matched_terms else 0.0
        return phrase_boost + 0.08 * coverage + recommendation_boost, matched_phrases + matched_terms

    def hybrid(
        self,
        query: str,
        top_k: int = 5,
        disease: str | None = None,
        rerank: bool = False,
        semantic_weight: float = 0.55,
    ) -> list[RetrievedEvidence]:
        intent = detect_query_intent(query)
        query_variants = expand_query(query, intent)
        candidate_k = max(50, top_k * 10)
        fused: dict[str, RetrievedEvidence] = {}

        for variant_index, variant in enumerate(query_variants):
            variant_semantic = self.semantic(variant, top_k=candidate_k, disease=disease)
            variant_bm25 = self.bm25(variant, top_k=candidate_k, disease=disease)
            phrases, query_terms = _query_signals(variant)

            for result in variant_semantic:
                item = fused.setdefault(
                    result.chunk.chunk_id,
                    RetrievedEvidence(result.chunk, 0.0, 0, "hybrid_multi_query_rrf", []),
                )
                item.score += semantic_weight / (20 + result.rank)
                signal, matched = self._content_signals(result, phrases, query_terms)
                item.score += signal * (1.0 if variant_index == 0 else 0.65)
                item.matched_terms = sorted(set(item.matched_terms + matched))

            for result in variant_bm25:
                item = fused.setdefault(
                    result.chunk.chunk_id,
                    RetrievedEvidence(result.chunk, 0.0, 0, "hybrid_multi_query_rrf", []),
                )
                item.score += (1.0 - semantic_weight) / (20 + result.rank)
                signal, matched = self._content_signals(result, phrases, query_terms)
                item.score += signal * (1.0 if variant_index == 0 else 0.65)
                item.matched_terms = sorted(set(item.matched_terms + matched))

        ranked = list(fused.values())
        ranked.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        for rank, item in enumerate(ranked, 1):
            item.rank = rank
            item.method = "hybrid_multi_query_rrf"

        if rerank:
            # Rerank the full candidate pool and truncate only after intent
            # calibration. This prevents a weak first-stage top-k from hiding a
            # direct symptoms/diagnosis chunk found by query expansion.
            ranked = self.reranker.rerank(query, ranked, len(ranked))

        return apply_intent_relevance(query, ranked, top_k, intent)
