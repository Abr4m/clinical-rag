from __future__ import annotations

from src.models import RetrievedEvidence

SYSTEM_PROMPT = """You are a cautious clinical evidence synthesizer. Use ONLY the supplied NICE evidence. Do not diagnose, invent facts, add dosages, infer missing values, or cite anything not present in the evidence. If the evidence does not answer the question, say that the evidence is insufficient. Distinguish a guideline recommendation from supporting context. Return concise prose, not medical advice."""


def build_prompt(query: str, evidence: list[RetrievedEvidence]) -> tuple[str, str]:
    blocks = []
    for item in evidence:
        chunk = item.chunk
        blocks.append(
            f"EVIDENCE {item.rank}\n"
            f"Guideline: {chunk.guideline_id}\n"
            f"Section: {chunk.section}\n"
            f"Pages: {chunk.page_start}-{chunk.page_end}\n"
            f"Chunk ID: {chunk.chunk_id}\n"
            f"Recommendation ID: {chunk.recommendation_id}\n"
            f"Text: {chunk.content}"
        )
    user_prompt = f"Clinical question: {query}\n\nRetrieved NICE evidence:\n\n" + "\n\n---\n\n".join(blocks) + "\n\nWrite a grounded answer based only on these passages."
    return SYSTEM_PROMPT, user_prompt
