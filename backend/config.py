"""
Central settings. Every value can be set in `.env` (copy `.env.example`). Keys are never printed or logged:
status() reports only whether a key is present.

LLM_PROVIDER   groq | anthropic           which backend llm.py talks to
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

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
_KEYS = {"groq": "GROQ_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
LLM_KEY_VAR = _KEYS.get(LLM_PROVIDER, "LLM_API_KEY")

# Models. Anthropic: a cheap model parses (short JSON); narration may use a stronger one.
_DEFAULT_PARSE = {"groq": "openai/gpt-oss-120b", "anthropic": "claude-haiku-4-5"}
LLM_MODEL_PARSE = os.getenv("LLM_MODEL_PARSE") or os.getenv("LLM_MODEL") or _DEFAULT_PARSE.get(LLM_PROVIDER, "")
LLM_MODEL_NARRATE = os.getenv("LLM_MODEL_NARRATE") or LLM_MODEL_PARSE
GROQ_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "20"))
LLM_MAX_TOKENS_PARSE = int(os.getenv("LLM_MAX_TOKENS_PARSE", "400"))
LLM_MAX_TOKENS_NARRATE = int(os.getenv("LLM_MAX_TOKENS_NARRATE", "600"))


def use_llm() -> bool:
    """Read at call time, so tests (conftest sets USE_LLM=false) and the UI toggle take effect."""
    return os.getenv("USE_LLM", "true").strip().lower() == "true" and bool(os.getenv(LLM_KEY_VAR, ""))


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
