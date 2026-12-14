"""Language-model backends with one interface.

QwenBackend  : Qwen2.5-0.5B-Instruct via Hugging Face transformers on CPU, greedy decoding (do_sample=False).
StubBackend  : deterministic fallback when the model cannot be loaded. Each task module (triage, rag, judge,
               input guard) checks `backend.is_stub` and uses its own documented rule instead of generation.

Select with the environment variable ZOMATO_LLM = "qwen" (default) or "stub".
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

LOGGER = logging.getLogger(__name__)
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_FILE = Path("logs") / "llm_cache.json"
_CACHE: dict | None = None


def _load_cache() -> dict:
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    return _CACHE


class StubBackend:
    is_stub = True
    name = "deterministic-stub"

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:  # pragma: no cover - not used for generation
        raise RuntimeError("StubBackend does not generate text; callers use their rule-based path.")


class QwenBackend:
    is_stub = False
    name = MODEL_NAME

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(42)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        """Greedy decoding is deterministic, so outputs are cached on disk (logs/, git-ignored) to make re-runs fast."""
        key = hashlib.sha256(f"{MODEL_NAME}|{max_new_tokens}|{prompt}".encode("utf-8")).hexdigest()
        cache = _load_cache()
        if key in cache:
            return cache[key]
        text = self._generate(prompt, max_new_tokens)
        cache[key] = text
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
        return text

    def _generate(self, prompt: str, max_new_tokens: int) -> str:
        messages = [{"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                                    return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tokenizer.eos_token_id)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_backend():
    """Load the local model once; fall back to the stub if it is unavailable."""
    if os.getenv("ZOMATO_LLM", "qwen").lower() == "stub":
        return StubBackend()
    try:
        return QwenBackend()
    except Exception as exc:  # noqa: BLE001 - any load failure means: use the stub
        LOGGER.warning("Falling back to StubBackend: %s", exc)
        return StubBackend()
