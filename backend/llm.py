"""
The optional language model, behind one small interface with two interchangeable backends.

    llm = get_llm()
    llm.complete_json(system, user, purpose="parse")      -> dict | None
    llm.complete(system, user, purpose="narrate")         -> str  | None

LLM_PROVIDER=groq       the `openai` client pointed at Groq's OpenAI-compatible URL (free tier)
LLM_PROVIDER=anthropic  the official `anthropic` SDK (ANTHROPIC_API_KEY in .env)

Credit-saving rules (Anthropic credits are few):
  * a cheap model parses (LLM_MODEL_PARSE), a stronger one only narrates if set (LLM_MODEL_NARRATE);
  * the long, fixed system prompt (generated from the catalog) carries cache_control, so repeated
    calls read it from Anthropic's prompt cache (if it is long enough to be cached for that model);
  * max_tokens stays small (a JSON plan, a short paragraph);
  * every answer is stored in a SQLite cache keyed by (provider, model, purpose, system, user), so
    the same question never costs twice, even after a restart.
Every failure (no key, offline, rate limit, refusal, bad JSON) returns None and the caller falls back
to rules and templates: the chatbot never depends on the LLM to answer.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

from backend import config

log = logging.getLogger(__name__)

# Current Anthropic models that take output_config.effort and, for the Opus/Sonnet/Fable line,
# server-side refusal fallbacks (fallbacks="default" routes by refusal category).
_EFFORT_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5", "claude-fable-5")
_FALLBACK_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-fable-5-2")


class AnswerCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, text TEXT, created REAL)")
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT text FROM answers WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, text: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?)", (key, text, time.time()))
            self._db.commit()


class LLM:
    def __init__(self):
        self.provider = config.LLM_PROVIDER
        self.calls = self.cache_hits = 0
        self.tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        self.last_error: str | None = None
        self._client = None
        self._cache: AnswerCache | None = None

    @property
    def enabled(self) -> bool:
        return config.use_llm() and self.provider in ("groq", "anthropic")

    def _model(self, purpose: str) -> str:
        return config.LLM_MODEL_NARRATE if purpose == "narrate" else config.LLM_MODEL_PARSE

    def _get_client(self):
        if self._client is None:
            if self.provider == "anthropic":
                import anthropic
                self._client = anthropic.Anthropic(api_key=os.getenv(config.LLM_KEY_VAR, ""),
                                                   timeout=config.LLM_TIMEOUT_S, max_retries=1)
            else:
                from openai import OpenAI
                self._client = OpenAI(base_url=config.GROQ_BASE_URL, api_key=os.getenv(config.LLM_KEY_VAR, ""),
                                      timeout=config.LLM_TIMEOUT_S, max_retries=1)
        return self._client

    # ------------------------------------------------------------------ backends
    def _anthropic(self, model: str, system: str, user: str, max_tokens: int) -> str | None:
        client = self._get_client()
        kwargs = dict(model=model, max_tokens=max_tokens,
                      system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                      messages=[{"role": "user", "content": user}])
        if model.startswith(_EFFORT_MODELS):
            kwargs["output_config"] = {"effort": "low"}          # short, routine answers
        if model.startswith(_FALLBACK_MODELS):
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = client.messages.create(**kwargs)
        u = resp.usage
        self.tokens["input"] += u.input_tokens or 0
        self.tokens["output"] += u.output_tokens or 0
        self.tokens["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        self.tokens["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        if resp.stop_reason == "refusal":
            self.last_error = "the model declined the request"
            return None
        return "".join(b.text for b in resp.content if b.type == "text").strip() or None

    def _groq(self, model: str, system: str, user: str, max_tokens: int, json_mode: bool) -> str | None:
        kwargs = dict(model=model, temperature=0 if json_mode else 0.3, max_tokens=max_tokens,
                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if "gpt-oss" in model:
            kwargs["extra_body"] = {"reasoning_effort": "low"}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._get_client().chat.completions.create(**kwargs)
        if resp.usage:
            self.tokens["input"] += resp.usage.prompt_tokens or 0
            self.tokens["output"] += resp.usage.completion_tokens or 0
        return (resp.choices[0].message.content or "").strip() or None

    # ------------------------------------------------------------------ interface
    def complete(self, system: str, user: str, purpose: str = "narrate", json_mode: bool = False,
                 max_tokens: int | None = None) -> str | None:
        if not self.enabled:
            return None
        model = self._model(purpose)
        max_tokens = max_tokens or (config.LLM_MAX_TOKENS_NARRATE if purpose == "narrate" else config.LLM_MAX_TOKENS_PARSE)
        key = hashlib.sha256(f"{self.provider}|{model}|{purpose}|{json_mode}|{system}|{user}".encode()).hexdigest()
        if self._cache is None:
            self._cache = AnswerCache(config.LLM_CACHE_PATH)
        hit = self._cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        t0 = time.perf_counter()
        try:
            text = (self._anthropic(model, system, user, max_tokens) if self.provider == "anthropic"
                    else self._groq(model, system, user, max_tokens, json_mode))
            self.calls += 1
            log.info("LLM %s call (%s) %.0f ms", purpose, model, (time.perf_counter() - t0) * 1000)
        except Exception as exc:  # noqa: BLE001  any API/network failure -> rules and templates
            self.last_error = f"{exc.__class__.__name__}: {str(exc)[:200]}"
            log.warning("LLM unavailable: %s", self.last_error)
            return None
        if text:
            self._cache.put(key, text)
        return text

    def complete_json(self, system: str, user: str, purpose: str = "parse", max_tokens: int | None = None) -> dict | None:
        text = self.complete(system, user, purpose=purpose, json_mode=True, max_tokens=max_tokens)
        if not text:
            return None
        m = re.search(r"\{.*\}", text, re.S)          # tolerate prose or code fences around the JSON
        try:
            js = json.loads(m.group(0) if m else text)
            return js if isinstance(js, dict) else None
        except (json.JSONDecodeError, AttributeError):
            self.last_error = "the LLM returned invalid JSON"
            return None

    def status(self) -> dict:
        """Safe to show in the UI: names and counts only, never a key."""
        return {"enabled": self.enabled, "provider": self.provider, "key_variable": config.LLM_KEY_VAR,
                "key_present": bool(os.getenv(config.LLM_KEY_VAR, "")), "model_parse": config.LLM_MODEL_PARSE,
                "model_narrate": config.LLM_MODEL_NARRATE, "calls": self.calls, "cache_hits": self.cache_hits,
                "tokens": dict(self.tokens), "last_error": self.last_error}


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        _llm = LLM()
    return _llm
