from __future__ import annotations

from typing import Any, List

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from pydantic import ConfigDict, Field

from src.phase2_retrieval.retrieval import RetrievalEngine


class ClinicalLangChainRetriever(BaseRetriever):
    """LangChain adapter; the underlying retrieval and medical metadata remain project-owned."""

    engine: Any = Field(exclude=True)
    method: str = "hybrid"
    top_k: int = 5
    disease: str | None = None
    rerank: bool = True
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> List[Document]:
        if self.method == "semantic":
            evidence = self.engine.semantic(query, self.top_k, self.disease)
        elif self.method == "bm25":
            evidence = self.engine.bm25(query, self.top_k, self.disease)
        else:
            evidence = self.engine.hybrid(query, self.top_k, self.disease, self.rerank)
        return [
            Document(
                page_content=item.chunk.content,
                metadata={
                    "chunk_id": item.chunk.chunk_id,
                    "guideline_id": item.chunk.guideline_id,
                    "disease": item.chunk.disease,
                    "section": item.chunk.section,
                    "subsection": item.chunk.subsection,
                    "recommendation_id": item.chunk.recommendation_id,
                    "page_start": item.chunk.page_start,
                    "page_end": item.chunk.page_end,
                    "retrieval_score": item.score,
                    "retrieval_method": item.method,
                },
            )
            for item in evidence
        ]


def build_langchain_evaluation_runnable(engine: RetrievalEngine, method: str = "hybrid", top_k: int = 5, disease: str | None = None, rerank: bool = True):
    retriever = ClinicalLangChainRetriever(engine=engine, method=method, top_k=top_k, disease=disease, rerank=rerank)
    return RunnableLambda(lambda query: {"query": query, "documents": retriever.invoke(query)})
