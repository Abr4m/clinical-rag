from __future__ import annotations

import os
import re
from typing import Any

from src.models import RetrievedEvidence
from src.phase2_retrieval.query_intent import detect_query_intent, normalize, relevance_for_chunk, stem, tokens

DEFAULT_RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
_GENERIC_TERMS = {"type", "2", "diabet", "diabetes", "diabetic", "adult", "adults"}


def _safe_scores(raw: Any, expected: int) -> list[float]:
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    values: list[float] = []
    for value in raw:
        if hasattr(value, "item"):
            value = value.item()
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            values.append(0.0)
    if len(values) != expected:
        return [0.0] * expected
    return values


class Reranker:
    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, allow_fallback: bool = True):
        self.model_name = model_name
        self.mode = "unloaded"
        self._model = None
        if model_name.lower() in {"disabled", "lexical", "none"}:
            self.mode = "intent-lexical-fallback"
            return
        try:
            from FlagEmbedding import FlagReranker
            self._model = FlagReranker(model_name, use_fp16=False)
            self.mode = "bge-reranker"
        except Exception:
            if not allow_fallback:
                raise
            self.mode = "intent-lexical-fallback"

    @staticmethod
    def _lexical_score(query: str, item: RetrievedEvidence) -> tuple[float, list[str]]:
        intent = detect_query_intent(query)
        content = item.chunk.content
        content_tokens = tokens(content)
        query_terms = tokens(query) - {stem(term) for term in _GENERIC_TERMS}
        matched_query_terms = sorted(term for term in query_terms if term in content_tokens)
        matched_intent = [term for term in intent.anchors if normalize(term) in normalize(content)]
        matched_expansion = [term for term in intent.expansion_terms if normalize(term) in normalize(content)]
        coverage = len(set(matched_query_terms)) / max(1, len(query_terms))
        intent_coverage = min(1.0, len(set(matched_expansion)) / 3.0)
        direct_score, direct_matches, _ = relevance_for_chunk(
            query,
            content,
            intent,
            section=item.chunk.section,
            subsection=item.chunk.subsection,
        )
        score = 0.35 * coverage + 0.25 * intent_coverage + 0.40 * direct_score
        return min(1.0, score), sorted(set(matched_query_terms + matched_intent + matched_expansion + direct_matches))

    def rerank(self, query: str, evidence: list[RetrievedEvidence], top_k: int) -> list[RetrievedEvidence]:
        if not evidence:
            return []

        if self._model is not None:
            try:
                raw_scores = self._model.compute_score([[query, item.chunk.content] for item in evidence], normalize=True)
                scores = _safe_scores(raw_scores, len(evidence))
                for item, score in zip(evidence, scores):
                    # Blend the cross-encoder score with a small deterministic
                    # directness signal so incidental keyword matches do not win.
                    direct_score, direct_matches, _ = relevance_for_chunk(
                        query,
                        item.chunk.content,
                        detect_query_intent(query),
                        section=item.chunk.section,
                        subsection=item.chunk.subsection,
                    )
                    item.score = 0.78 * max(0.0, min(1.0, score)) + 0.22 * direct_score
                    item.matched_terms = sorted(set(item.matched_terms + direct_matches))
            except Exception:
                # Keep the API available when a locally installed
                # FlagEmbedding/Transformers pair is incompatible.
                self.mode = "intent-lexical-fallback"
                self._model = None

        if self._model is None:
            self.mode = "intent-lexical-fallback"
            for item in evidence:
                item.score, item.matched_terms = self._lexical_score(query, item)

        ranked = sorted(evidence, key=lambda item: (-item.score, item.chunk.chunk_id))[:top_k]
        for rank, item in enumerate(ranked, 1):
            item.rank = rank
            item.method = "bge_intent_reranked" if self.mode == "bge-reranker" else "intent_lexical_reranked_fallback"
        return ranked
