"""Phase 5: the optional LLM layer. No network: the provider client is replaced by a fake."""
import json
from types import SimpleNamespace

import pytest

from backend import config
from backend.llm import LLM


class FakeAnthropic:
    """Records requests; answers with canned text."""

    def __init__(self, text='{"op": "rank"}', stop_reason="end_turn"):
        self.requests, self.text, self.stop_reason = [], text, stop_reason
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        usage = SimpleNamespace(input_tokens=900, output_tokens=12, cache_read_input_tokens=800,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(stop_reason=self.stop_reason, usage=usage,
                               content=[SimpleNamespace(type="text", text=self.text)])


@pytest.fixture
def anthropic_llm(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_LLM", "true")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")
    monkeypatch.setattr(config, "LLM_PROVIDERS", ["anthropic"])
    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(config, "LLM_KEY_VAR", "ANTHROPIC_API_KEY")
    monkeypatch.setattr(config, "LLM_MODEL_PARSE", "claude-haiku-4-5")
    monkeypatch.setattr(config, "LLM_MODEL_NARRATE", "claude-sonnet-5-5")
    monkeypatch.setattr(config, "LLM_CACHE_PATH", tmp_path / "llm.sqlite")
    llm = LLM()
    fake = FakeAnthropic()
    llm._client = fake
    return llm, fake


def test_tests_run_without_the_llm():
    assert not LLM().enabled                                   # conftest sets USE_LLM=false


def test_parse_request_is_small_and_caches_the_system_prompt(anthropic_llm):
    llm, fake = anthropic_llm
    assert llm.complete_json("SYSTEM " * 50, "Question: top states") == {"op": "rank"}
    req = fake.requests[0]
    assert req["model"] == "claude-haiku-4-5" and req["max_tokens"] == config.LLM_MAX_TOKENS_PARSE
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "output_config" not in req and "temperature" not in req   # Haiku 4.5 takes neither here
    assert llm.status()["tokens"]["cache_read"] == 800


def test_the_same_question_never_costs_twice(anthropic_llm, tmp_path):
    llm, fake = anthropic_llm
    llm.complete_json("S", "Question: x")
    llm.complete_json("S", "Question: x")
    assert len(fake.requests) == 1 and llm.cache_hits == 1
    again = LLM()                                              # a restart: the SQLite cache persists
    again._client = fake
    again.complete_json("S", "Question: x")
    assert len(fake.requests) == 1


def test_narration_model_uses_low_effort_and_fallbacks(anthropic_llm):
    llm, fake = anthropic_llm
    fake.text = "Italy had the most cases."
    assert llm.complete("S", "FACTS", purpose="narrate") == "Italy had the most cases."
    req = fake.requests[0]
    assert req["model"] == "claude-sonnet-5-5" and req["output_config"] == {"effort": "low"}
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]


def test_refusals_and_bad_json_fall_back_to_rules(anthropic_llm):
    llm, fake = anthropic_llm
    fake.stop_reason = "refusal"
    assert llm.complete_json("S", "Question: y") is None
    fake.stop_reason, fake.text = "end_turn", "not json at all"
    assert llm.complete_json("S", "Question: z") is None and "invalid JSON" in llm.last_error


def test_api_errors_fall_back(anthropic_llm):
    llm, fake = anthropic_llm

    def boom(**kw):
        raise ConnectionError("offline")
    fake.messages.create = boom
    assert llm.complete_json("S", "Question: w") is None and "offline" in llm.last_error


def test_status_never_shows_the_key(anthropic_llm):
    llm, _ = anthropic_llm
    shown = json.dumps(llm.status())
    assert "test-not-a-real-key" not in shown and '"key_present": true' in shown


class FakeGroq:
    def __init__(self, text='{"op": "trend"}'):
        self.requests, self.text = [], text
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=self.text))])


@pytest.fixture
def chain_llm(anthropic_llm, monkeypatch):
    """Haiku 5.5 first, Groq second: the default chain (docs/DESIGN_V2.md §9)."""
    llm, fake = anthropic_llm
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setattr(config, "LLM_PROVIDERS", ["anthropic", "groq"])
    monkeypatch.setattr(config, "LLM_MODEL_PARSE", "claude-haiku-5-5")
    llm.providers = ["anthropic", "groq"]
    groq = FakeGroq()
    llm._clients["groq"] = groq
    return llm, fake, groq


def test_default_chain_is_haiku_then_groq():
    assert config.MODELS["anthropic"]["parse"].startswith("claude-haiku") and "groq" in config.MODELS


def test_haiku_5_5_answers_first_with_low_effort_and_room_to_think(chain_llm):
    llm, fake, groq = chain_llm
    assert llm.complete_json("S", "Question: a") == {"op": "rank"}
    req = fake.requests[0]
    assert req["model"] == "claude-haiku-5-5" and req["output_config"] == {"effort": "low"}
    assert req["max_tokens"] == config.LLM_MAX_TOKENS_THINKING and "fallbacks" not in req   # no server fallback on Haiku
    assert groq.requests == [] and llm.status()["last_provider"] == "anthropic"


def test_groq_takes_over_when_haiku_fails_or_returns_bad_json(chain_llm):
    llm, fake, groq = chain_llm

    def boom(**kw):
        raise ConnectionError("rate limited")
    fake.messages.create = boom
    assert llm.complete_json("S", "Question: b") == {"op": "trend"} and llm.last_provider == "groq"
    fake.messages.create = fake._create
    fake.text = "no json here"
    assert llm.complete_json("S", "Question: c") == {"op": "trend"}          # invalid JSON: next provider
    assert llm.status()["providers"]["groq"]["replies"] == 2


def test_a_provider_without_a_key_is_skipped(chain_llm, monkeypatch):
    llm, fake, groq = chain_llm
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert llm.complete_json("S", "Question: d") == {"op": "trend"} and fake.requests == []


# ---------- the LLM only fills gaps, and only with valid values ----------

def test_merge_llm_validates_and_never_overrules_the_rules(synthetic_catalog):
    from backend.entities import EntityLinker
    from backend.nlu import merge_llm
    linker = EntityLinker(synthetic_catalog)
    slots = {"op": "rank", "cuboid": "spatiotemporal", "measure": "Confirmed", "group_by": None, "places": [],
             "start": None, "end": None, "top_n": None}
    js = {"op": "trend", "measure": "Deaths", "group_by": "hesitancyScore", "cuboid": "climate", "top_n": 500,
          "start": "2020-01-05", "end": "2020-01-09", "places": ["Lazio"]}
    out, changed = merge_llm(slots, {"op", "measure"}, js, synthetic_catalog, linker)
    assert out["op"] == "rank" and out["measure"] == "Confirmed"             # stated by the rules: kept
    assert out["group_by"] == "hesitancyScore" and (out["start"], out["end"]) == ("2020-01-05", "2020-01-09")
    assert out["cuboid"] == "spatiotemporal" and out["top_n"] is None        # climate has no data; 500 > 50
    assert [p["name"] for p in out["places"]] == ["Lazio"]                   # re-linked through the linker
    assert changed == {"group_by", "time", "places"}


def test_llm_system_prompt_is_generated_from_the_catalog(synthetic_catalog):
    from backend.nlu import llm_system
    text = llm_system(synthetic_catalog)
    assert "spatiotemporal: measures Confirmed/Deaths" in text and "airpollution" in text
    assert "climate" not in text                                              # no data, not offered
    assert llm_system(synthetic_catalog) == text                              # stable: cacheable prefix
