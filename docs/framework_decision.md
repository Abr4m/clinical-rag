# LangChain and LangGraph Decision

## Decision

For the current project, **do not add LangGraph** and do not make LangChain a core dependency. The project now includes **LangChain Core as an evaluation adapter**. The modular Python pipeline remains explicit and testable, while LangChain is used to expose retrieved chunks as `Document` objects and run evaluation Runnables.

## Rationale

The project already has explicit modules for extraction, metadata, embeddings, ChromaDB, BM25, hybrid retrieval, reranking, risk classification, evidence sufficiency, grounded prompting, claim validation, citation validation, and the final safety decision. Introducing a second orchestration abstraction would make the clinical traceability path harder to audit without improving retrieval quality by itself.

LangChain can be useful for standardizing LLM and vector-store adapters. Its official Groq integration is available as `langchain-groq`, and Groq also supports an OpenAI-compatible API directly [1] [2]. The current implementation keeps the direct HTTP-compatible provider abstraction for production calls and adds LangChain Core only in `src/evaluation_langchain.py` and `evaluation/scripts/run_langchain_evaluation.py`. This preserves an unambiguous audit trail while making LangChain evaluation reproducible.

LangGraph is designed for stateful, branching, checkpointed, multi-step agent workflows. This project should not behave like an autonomous agent: the safety path must be deterministic, bounded, and refusal-first. LangGraph may become appropriate later if the system adds human review checkpoints, structured escalation, or durable multi-actor workflows, but it is not necessary for the current single-query clinical RAG flow.

## Recommended architecture

```text
FastAPI / React
      |
RAG Orchestrator
      |
Risk -> Chroma/BM25/Hybrid -> BGE Reranker -> Evidence Sufficiency
      |
Ollama Qwen OR Groq OpenAI-compatible provider
      |
Claim Verification -> Citation Validation -> Safety Decision
```

## Final recommendation

Use **LangChain Core as an evaluation adapter**, not as a replacement for ChromaDB, BGE, or the safety validators. The implemented adapter reports metadata integrity and Precision@K for semantic, BM25, hybrid, and reranked retrieval. Do not add LangGraph unless there is a real need for durable state or human-in-the-loop branching.

## References

[1]: https://console.groq.com/docs/openai "Groq OpenAI-compatible API"

[2]: https://docs.langchain.com/oss/python/integrations/chat/groq "LangChain ChatGroq integration"
