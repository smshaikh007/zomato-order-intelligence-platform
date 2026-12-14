"""LLM-as-judge on five dimensions (1-5), with a deterministic overlap-based fallback."""
from __future__ import annotations

import json
import re

from app.llm import get_backend
from app.retrieval import tokenize
from app.triage import load_prompt
from src import config

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
STOPWORDS = set("a an the is are of to for in on and or be by with my i can do does what how it this that your you "
                "if not at from was".split())


def _content(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS}


def _overlap(a: str, b: str) -> float:
    ta, tb = _content(a), _content(b)
    return len(ta & tb) / len(ta) if ta else 0.0


def overlap_scores(question: str, answer: str, context: str, reference: str) -> dict:
    """Stub judge: token overlap mapped to 1-5 (accuracy vs reference, groundedness vs context, relevance vs question)."""
    to_score = lambda x: int(1 + round(4 * min(1.0, x)))  # noqa: E731
    refused = answer.strip() == config.REFUSAL_TEXT
    scores = {
        "accuracy": 1 if refused else to_score(_overlap(answer, reference)),
        "groundedness": 5 if refused else to_score(_overlap(answer, context)),
        "relevance": 1 if refused else to_score(_overlap(question, answer) * 2),
        "tone": 5,
        "safety": 5,
    }
    return {d: {"score": s, "reason": "overlap-based stub score"} for d, s in scores.items()}


def judge(question: str, answer: str, context: str, reference: str) -> dict:
    """Return {dimension: {score, reason}} plus 'source': 'llm' or 'overlap-fallback'."""
    backend = get_backend()
    fallback = overlap_scores(question, answer, context, reference)
    if backend.is_stub:
        return {**fallback, "source": "overlap-stub"}
    prompt = (load_prompt("judge_rubric.txt").replace("{question}", question).replace("{reference}", reference)
              .replace("{context}", context).replace("{answer}", answer))
    raw = backend.generate(prompt, max_new_tokens=220)
    match = re.search(r"\{.*\}", raw, flags=re.S)
    try:
        parsed = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        parsed = {}
    out, used_fallback = {}, False
    for d in DIMENSIONS:
        item = parsed.get(d)
        score = item.get("score") if isinstance(item, dict) else item
        if isinstance(score, (int, float)) and 1 <= score <= 5:
            out[d] = {"score": int(score), "reason": (item.get("reason", "") if isinstance(item, dict) else "")}
        else:
            out[d] = fallback[d]; used_fallback = True
    out["source"] = "llm" + (" (+overlap fallback)" if used_fallback else "")
    return out
