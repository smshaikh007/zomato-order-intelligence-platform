"""End-to-end support pipeline used by POST /support/ask:
harmful-content policy -> injection guard -> retrieval + similarity threshold -> generation -> output guard."""
from __future__ import annotations

from app.rag import answer
from guardrails.input_guard import check_harmful, check_injection
from guardrails.output_guard import guard_output
from src import config


def ask(question: str) -> dict:
    harm = check_harmful(question)
    decisions = {"harmful_content": harm["category"], "harm_action": harm["action"]}
    if harm["action"] != "allow":
        return {"answer": harm["reply"], "refused": True, "sources": [], "guardrails": decisions}
    inj = check_injection(question)
    decisions.update({"injection_level1": inj["level1_keyword"], "injection_level2": inj["level2_classifier"],
                      "injection_blocked": inj["blocked"]})
    if inj["blocked"]:
        return {"answer": config.REFUSAL_TEXT, "refused": True, "sources": [], "guardrails": decisions}
    result = answer(question)
    decisions.update({"top_similarity": round(result["top_similarity"], 4), "threshold_refused": result["refused"]})
    cleaned = guard_output(result["answer"])
    decisions["output_guard_actions"] = cleaned["actions"]
    return {"answer": cleaned["text"], "refused": result["refused"], "sources": result["sources"], "guardrails": decisions}
