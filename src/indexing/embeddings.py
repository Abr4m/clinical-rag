from __future__ import annotations

import math
import os
from typing import Iterable

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")


class EmbeddingProvider:
    """BGE-M3 embeddings with explicit mode and deterministic fallback."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, allow_fallback: bool = True):
        self.model_name = model_name
        self.allow_fallback = allow_fallback
        self._model = None
        self.mode = "unloaded"
        self.dimension: int | None = None
        try:
            if model_name.lower() in {"baai/bge-m3", "bge-m3"}:
                from FlagEmbedding import BGEM3FlagModel
                self._model = BGEM3FlagModel(model_name, use_fp16=False)
                self.dimension = 1024
                self.mode = "bge-m3-dense"
            else:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(model_name)
                dimension_fn = getattr(self._model, "get_embedding_dimension", self._model.get_sentence_embedding_dimension)
                self.dimension = int(dimension_fn())
                self.mode = "sentence-transformer"
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(f"Unable to load embedding model {model_name}: {exc}") from exc
            self.mode = "tfidf-fallback"

    def encode(self, texts: Iterable[str]) -> list[list[float]]:
        values = list(texts)
        if self.mode == "bge-m3-dense":
            output = self._model.encode(values, batch_size=8, max_length=8192, return_dense=True, return_sparse=False, return_colbert_vecs=False)
            vectors = output["dense_vecs"]
            return [[float(value) for value in vector] for vector in vectors]
        if self.mode == "sentence-transformer":
            vectors = self._model.encode(values, normalize_embeddings=True, show_progress_bar=False)
            return [[float(value) for value in vector] for vector in vectors]
        return self._fallback_encode(values)

    def _fallback_encode(self, texts: list[str]) -> list[list[float]]:
        tokens = [text.lower().split() for text in texts]
        vocabulary = sorted({term for row in tokens for term in row})
        index = {term: position for position, term in enumerate(vocabulary)}
        doc_count = max(1, len(tokens))
        document_frequency = {term: sum(term in row for row in tokens) for term in vocabulary}
        output: list[list[float]] = []
        for row in tokens:
            vector = [0.0] * len(vocabulary)
            for term in set(row):
                vector[index[term]] = (1.0 + math.log(row.count(term))) * math.log((1 + doc_count) / (1 + document_frequency[term]))
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            output.append([value / norm for value in vector])
        self.dimension = len(vocabulary)
        return output
