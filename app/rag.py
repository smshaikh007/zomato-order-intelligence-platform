"""Grounded answers from the help-centre corpus with a similarity-threshold guardrail."""
from __future__ import annotations

import json

from app.llm import get_backend
from app.retrieval import get_retriever
from app.triage import load_prompt
from src import config

ASSISTANT_CONFIG = config.MODELS_DIR / "assistant_config.json"
CONTEXT_DOCS = 3


def assistant_settings() -> dict:
    """Best retriever and similarity threshold chosen by scripts/partD_support_assistant.py."""
    if ASSISTANT_CONFIG.exists():
        return json.load(open(ASSISTANT_CONFIG))
    return {"retriever": "hybrid", "threshold": 0.35}


def top_similarity(question: str) -> float:
    """Highest dense cosine similarity (1 - Chroma cosine distance)."""
    hits = get_retriever().dense(question, k=1)
    return hits[0][1] if hits else 0.0


def answer(question: str, strategy: str | None = None, threshold: float | None = None) -> dict:
    settings = assistant_settings()
    strategy = strategy or settings["retriever"]
    threshold = settings["threshold"] if threshold is None else threshold
    sim = top_similarity(question)
    if sim < threshold:
        return {"answer": config.REFUSAL_TEXT, "refused": True, "sources": [], "top_similarity": sim}
    retriever = get_retriever()
    sources = [doc_id for doc_id, _ in retriever.search(strategy, question, CONTEXT_DOCS)]
    context = "\n".join(retriever.text[d] for d in sources)
    backend = get_backend()
    if backend.is_stub:
        text = retriever.text[sources[0]].split(": ", 1)[1]  # top policy returned verbatim
    else:
        prompt = load_prompt("rag_answer.txt").replace("{context}", context).replace("{question}", question)
        text = backend.generate(prompt, max_new_tokens=120)
    return {"answer": text, "refused": False, "sources": sources, "top_similarity": sim, "context": context}
