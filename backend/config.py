"""
Central settings. Every value can be set in `.env` (copy `.env.example`). Keys are never printed or logged:
status() reports only whether a key is present.

LLM_PROVIDERS  anthropic,groq            the LLM providers, tried in this order (default: Claude Haiku 5.5, then Groq)
USE_LLM        true | false               false = rules + templates only (tests always run this way)
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)

DATA_DIR = ROOT / "data"
CATALOG_PATH = DATA_DIR / "catalog.json"
LLM_CACHE_PATH = Path(os.getenv("LLM_CACHE", DATA_DIR / "cache" / "llm.sqlite"))

_KEYS = {"groq": "GROQ_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
# Provider chain (docs/DESIGN_V2.md §9: Anthropic Haiku -> Groq -> rules). A provider whose key is missing is
# skipped; one that fails (network, rate limit, refusal, bad JSON) hands the call to the next.
LLM_PROVIDERS = [p.strip().lower() for p in os.getenv("LLM_PROVIDERS", "anthropic,groq").split(",")
                 if p.strip().lower() in _KEYS]
LLM_PROVIDER = LLM_PROVIDERS[0] if LLM_PROVIDERS else "none"          # the primary
LLM_KEY_VAR = _KEYS.get(LLM_PROVIDER, "LLM_API_KEY")

# Models per provider. Parsing is short JSON, so a cheap model; narration may use a stronger one.
MODELS = {
    "anthropic": {"parse": os.getenv("ANTHROPIC_MODEL_PARSE") or os.getenv("LLM_MODEL_PARSE") or "claude-haiku-5-5",
                  "narrate": os.getenv("ANTHROPIC_MODEL_NARRATE") or os.getenv("LLM_MODEL_NARRATE") or "claude-haiku-5-5"},
    "groq": {"parse": os.getenv("GROQ_MODEL_PARSE") or "openai/gpt-oss-120b",
             "narrate": os.getenv("GROQ_MODEL_NARRATE") or "openai/gpt-oss-120b"},
}
LLM_MODEL_PARSE = MODELS.get(LLM_PROVIDER, {}).get("parse", "")
LLM_MODEL_NARRATE = MODELS.get(LLM_PROVIDER, {}).get("narrate", "")
GROQ_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "20"))
LLM_MAX_TOKENS_PARSE = int(os.getenv("LLM_MAX_TOKENS_PARSE", "400"))
LLM_MAX_TOKENS_NARRATE = int(os.getenv("LLM_MAX_TOKENS_NARRATE", "600"))
# models that think before answering (Haiku 5.5 and later) count thinking in max_tokens: give them room
LLM_MAX_TOKENS_THINKING = int(os.getenv("LLM_MAX_TOKENS_THINKING", "4096"))
# parse calls: "adaptive" (the model may think first) or "disabled" (Haiku 5.5 accepts it at effort low)
LLM_PARSE_THINKING = os.getenv("LLM_PARSE_THINKING", "adaptive").strip().lower()


def use_llm() -> bool:
    """Read at call time, so tests (conftest sets USE_LLM=false) and the UI toggle take effect."""
    return os.getenv("USE_LLM", "true").strip().lower() == "true" and bool(providers_with_keys())


def key_var(provider: str) -> str:
    return _KEYS.get(provider, "LLM_API_KEY")


def providers_with_keys() -> list[str]:
    return [p for p in LLM_PROVIDERS if os.getenv(key_var(p), "")]


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
