"""
The optional language model, behind one small interface with two interchangeable backends.

    llm = get_llm()
    llm.complete_json(system, user, purpose="parse")      -> dict | None
    llm.complete(system, user, purpose="narrate")         -> str  | None

LLM_PROVIDERS=anthropic,groq (default)  tried in order; a provider without a key is skipped, a failing one
                                       hands over to the next, and the rules answer when all fail
  anthropic  the official `anthropic` SDK, Claude Haiku 5.5 by default (ANTHROPIC_API_KEY)
  groq       the `openai` client pointed at Groq's OpenAI-compatible URL (GROQ_API_KEY, free tier)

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


def schema_tag(schema: dict | None) -> str:
    """A short fingerprint of a JSON schema for cache keys ('' without one, so old keys stay valid)."""
    if schema is None:
        return ""
    return "|schema:" + hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()[:16]


def variant_tag(purpose: str) -> str:
    """Request settings that change replies, for cache keys ('' for the defaults, so old keys stay valid)."""
    return "|thinking:disabled" if purpose == "parse" and config.LLM_PARSE_THINKING == "disabled" else ""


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
    """Tries each configured provider in order (config.LLM_PROVIDERS); the first usable reply wins."""

    def __init__(self):
        self.providers = list(config.LLM_PROVIDERS)
        self.provider = config.LLM_PROVIDER                # the primary (kept for the UI and old callers)
        self.calls = self.cache_hits = 0
        self.served: dict[str, int] = {}                   # replies per provider
        self.tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        self.last_error: str | None = None
        self.last_provider: str | None = None
        self.call_log: list[dict] = []                     # per real call: ms, tokens, cache, stop reason
        self._last_usage: dict = {}
        self._clients: dict = {}
        self._cache: AnswerCache | None = None

    @property
    def enabled(self) -> bool:
        return config.use_llm()

    @property
    def _client(self):                                     # the primary's client (tests replace it)
        return self._clients.get(self.provider)

    @_client.setter
    def _client(self, value) -> None:
        self._clients[self.provider] = value

    def _model(self, purpose: str, provider: str | None = None) -> str:
        p = provider or self.provider
        if p == config.LLM_PROVIDER:                       # module-level names stay the primary's (tests patch them)
            return config.LLM_MODEL_NARRATE if purpose == "narrate" else config.LLM_MODEL_PARSE
        return config.MODELS[p]["narrate" if purpose == "narrate" else "parse"]

    def _get_client(self, provider: str):
        if provider not in self._clients:
            key = os.getenv(config.key_var(provider), "")
            if provider == "anthropic":
                import anthropic
                self._clients[provider] = anthropic.Anthropic(api_key=key, timeout=config.LLM_TIMEOUT_S, max_retries=1)
            else:
                from openai import OpenAI
                self._clients[provider] = OpenAI(base_url=config.GROQ_BASE_URL, api_key=key,
                                                 timeout=config.LLM_TIMEOUT_S, max_retries=1)
        return self._clients[provider]

    # ------------------------------------------------------------------ backends
    def _anthropic(self, model: str, system: str, user: str, max_tokens: int, schema: dict | None = None,
                   purpose: str = "parse") -> str | None:
        client = self._get_client("anthropic")
        kwargs = dict(model=model, max_tokens=max_tokens,
                      system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                      messages=[{"role": "user", "content": user}])
        out: dict = {}
        if model.startswith(_EFFORT_MODELS):
            # thinking models: low effort for short routine answers, and room for the thinking itself
            out["effort"] = "low"
            kwargs["max_tokens"] = max(max_tokens, config.LLM_MAX_TOKENS_THINKING)
        if purpose == "parse" and config.LLM_PARSE_THINKING == "disabled" and model.startswith(_EFFORT_MODELS):
            kwargs["thinking"] = {"type": "disabled"}       # accepted at effort high or below
        if schema is not None:
            # native structured outputs: the reply is guaranteed to follow the schema (compiled grammar,
            # cached 24 h by the API while the schema's structure does not change)
            out["format"] = {"type": "json_schema", "schema": schema}
        if out:
            kwargs["output_config"] = out
        if model.startswith(_FALLBACK_MODELS):
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = client.messages.create(**kwargs)
        u = resp.usage
        self._last_usage = {"input": u.input_tokens or 0, "output": u.output_tokens or 0,
                            "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                            "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
                            "stop": resp.stop_reason}
        self.tokens["input"] += u.input_tokens or 0
        self.tokens["output"] += u.output_tokens or 0
        self.tokens["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        self.tokens["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        if resp.stop_reason == "refusal":
            self.last_error = "the model declined the request"
            return None
        if resp.stop_reason == "max_tokens":
            self.last_error = "the reply was cut off at max_tokens"
            return None
        return "".join(b.text for b in resp.content if b.type == "text").strip() or None

    def _groq(self, model: str, system: str, user: str, max_tokens: int, json_mode: bool,
              schema: dict | None = None) -> str | None:
        kwargs = dict(model=model, temperature=0 if json_mode else 0.3, max_tokens=max_tokens,
                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if "gpt-oss" in model:
            kwargs["extra_body"] = {"reasoning_effort": "low"}
        if schema is not None:
            kwargs["max_tokens"] = max(max_tokens, 2000)          # reasoning counts against max_tokens
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "plan", "schema": schema, "strict": True}}
        elif json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self._get_client("groq").chat.completions.create(**kwargs)
        except Exception:  # noqa: BLE001  a model without strict schemas: plain JSON mode (validated by the caller)
            if schema is None:
                raise
            kwargs["response_format"] = {"type": "json_object"}
            resp = self._get_client("groq").chat.completions.create(**kwargs)
        if resp.usage:
            self._last_usage = {"input": resp.usage.prompt_tokens or 0, "output": resp.usage.completion_tokens or 0,
                                "cache_read": 0, "cache_write": 0, "stop": resp.choices[0].finish_reason}
            self.tokens["input"] += resp.usage.prompt_tokens or 0
            self.tokens["output"] += resp.usage.completion_tokens or 0
        return (resp.choices[0].message.content or "").strip() or None

    # ------------------------------------------------------------------ interface
    def complete(self, system: str, user: str, purpose: str = "narrate", json_mode: bool = False,
                 max_tokens: int | None = None, valid=None, schema: dict | None = None) -> str | None:
        """The first provider's usable reply. `valid(text) -> bool` rejects a reply (e.g. bad JSON) so the
        next provider is tried."""
        if not self.enabled:
            return None
        max_tokens = max_tokens or (config.LLM_MAX_TOKENS_NARRATE if purpose == "narrate" else config.LLM_MAX_TOKENS_PARSE)
        chain = [p for p in self.providers if p in config.providers_with_keys()]
        models = [f"{p}:{self._model(purpose, p)}" for p in chain]
        tag = schema_tag(schema) + variant_tag(purpose)
        key = hashlib.sha256(f"{'>'.join(models)}|{purpose}|{json_mode}{tag}|{system}|{user}".encode()).hexdigest()
        if self._cache is None:
            self._cache = AnswerCache(config.LLM_CACHE_PATH)
        hit = self._cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        for p in chain:
            model = self._model(purpose, p)
            t0 = time.perf_counter()
            try:
                self._last_usage = {}
                text = (self._anthropic(model, system, user, max_tokens, schema, purpose) if p == "anthropic"
                        else self._groq(model, system, user, max_tokens, json_mode, schema))
                self.calls += 1
                ms = (time.perf_counter() - t0) * 1000
                # per-call timing, for the latency question (what drives parse time: output and thinking
                # tokens, cache hits, provider)
                self.call_log.append({"provider": p, "model": model, "purpose": purpose, "ms": round(ms),
                                      **self._last_usage})
                log.info("LLM %s call (%s) %.0f ms %s", purpose, model, ms, self._last_usage)
            except Exception as exc:  # noqa: BLE001  any API/network failure -> the next provider
                self.last_error = f"{p}: {exc.__class__.__name__}: {str(exc)[:200]}"
                log.warning("LLM unavailable: %s", self.last_error)
                continue
            if text and (valid is None or valid(text)):
                self.served[p] = self.served.get(p, 0) + 1
                self.last_provider = p
                self._cache.put(key, text)
                return text
            if text:
                self.last_error = f"{p}: the LLM returned invalid JSON"
        return None

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        m = re.search(r"\{.*\}", text, re.S)          # tolerate prose or code fences around the JSON
        try:
            js = json.loads(m.group(0) if m else text)
            return js if isinstance(js, dict) else None
        except (json.JSONDecodeError, AttributeError):
            return None

    def complete_json(self, system: str, user: str, purpose: str = "parse", max_tokens: int | None = None,
                      schema: dict | None = None) -> dict | None:
        text = self.complete(system, user, purpose=purpose, json_mode=True, max_tokens=max_tokens,
                             valid=lambda t: self._parse_json(t) is not None, schema=schema)
        if not text:
            return None
        js = self._parse_json(text)
        if js is None:
            self.last_error = "the LLM returned invalid JSON"
        return js

    def status(self) -> dict:
        """Safe to show in the UI: names and counts only, never a key."""
        have = config.providers_with_keys()
        return {"enabled": self.enabled, "provider": self.provider, "chain": self.providers,
                "key_variable": config.LLM_KEY_VAR, "key_present": self.provider in have,
                "providers": {p: {"key_variable": config.key_var(p), "key_present": p in have,
                                  "model_parse": self._model("parse", p), "model_narrate": self._model("narrate", p),
                                  "replies": self.served.get(p, 0)} for p in self.providers},
                "model_parse": config.LLM_MODEL_PARSE, "model_narrate": config.LLM_MODEL_NARRATE,
                "calls": self.calls, "cache_hits": self.cache_hits, "last_provider": self.last_provider,
                "tokens": dict(self.tokens), "last_error": self.last_error}


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        _llm = LLM()
    return _llm
