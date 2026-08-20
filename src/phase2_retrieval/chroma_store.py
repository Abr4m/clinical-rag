from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb

from src.config.settings import INDEX_DIR
from src.indexing.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingProvider
from src.models import Chunk, RetrievedEvidence

COLLECTION_NAME = "nice_clinical_guidelines"
CHROMA_DIR = INDEX_DIR / "chroma"


def _metadata(chunk: Chunk) -> dict[str, Any]:
    return {
        "document_id": chunk.document_id,
        "guideline_id": chunk.guideline_id,
        "organization": chunk.organization,
        "disease": chunk.disease,
        "clinical_scope": chunk.clinical_scope,
        "document_title": chunk.document_title,
        "section": chunk.section or "",
        "subsection": chunk.subsection or "",
        "recommendation_id": chunk.recommendation_id or "",
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "publication_date": chunk.publication_date or "",
        "last_updated": chunk.last_updated or "",
        "source_url": chunk.source_url or "",
        "source_sha256": chunk.source_sha256,
    }


def get_client(path: Path = CHROMA_DIR) -> chromadb.PersistentClient:
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


class ChromaStore:
    def __init__(self, path: Path = CHROMA_DIR, collection_name: str = COLLECTION_NAME, embedding_model: str | None = None):
        self.path = path
        self.collection_name = collection_name
        self.client = get_client(path)
        configured_model = embedding_model or DEFAULT_EMBEDDING_MODEL
        self.collection = self.client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine", "embedding_model": configured_model})
        persisted_model = (self.collection.metadata or {}).get("embedding_model")
        selected_model = embedding_model or persisted_model or configured_model
        self.embedder = EmbeddingProvider(str(selected_model))

    @property
    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(name=self.collection_name, metadata={"hnsw:space": "cosine", "embedding_model": self.embedder.model_name})

    def upsert(self, chunks: list[Chunk], batch_size: int = 64) -> int:
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            embeddings = self.embedder.encode([chunk.content for chunk in batch])
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.content for chunk in batch],
                metadatas=[_metadata(chunk) for chunk in batch],
                embeddings=embeddings,
            )
            total += len(batch)
        return total

    def query(self, query: str, top_k: int = 5, disease: str | None = None, guideline_id: str | None = None) -> list[RetrievedEvidence]:
        where = None
        if disease and guideline_id:
            where = {"$and": [{"disease": disease}, {"guideline_id": guideline_id}]}
        elif disease:
            where = {"disease": disease}
        elif guideline_id:
            where = {"guideline_id": guideline_id}
        result = self.collection.query(query_embeddings=self.embedder.encode([query]), n_results=top_k, where=where, include=["documents", "metadatas", "distances"])
        evidence: list[RetrievedEvidence] = []
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        for rank, (chunk_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances), 1):
            chunk = Chunk(
                chunk_id=chunk_id,
                document_id=metadata.get("document_id", ""),
                guideline_id=metadata.get("guideline_id", ""),
                organization=metadata.get("organization", ""),
                disease=metadata.get("disease", ""),
                clinical_scope=metadata.get("clinical_scope", ""),
                document_title=metadata.get("document_title", ""),
                section=metadata.get("section") or None,
                subsection=metadata.get("subsection") or None,
                recommendation_id=metadata.get("recommendation_id") or None,
                page_start=int(metadata.get("page_start", 0)),
                page_end=int(metadata.get("page_end", 0)),
                publication_date=metadata.get("publication_date") or None,
                last_updated=metadata.get("last_updated") or None,
                source_url=metadata.get("source_url") or None,
                content=document,
                token_count=len(document.split()),
                source_sha256=metadata.get("source_sha256", ""),
            )
            evidence.append(RetrievedEvidence(chunk, max(0.0, 1.0 - float(distance)), rank, "chromadb_embeddings", []))
        return evidence
