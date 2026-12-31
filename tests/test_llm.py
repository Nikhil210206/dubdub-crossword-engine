from __future__ import annotations

import json

import httpx
import openai
import pytest
from pydantic import BaseModel

from crossword.config import ModelSpec
from crossword.llm import client as client_module
from crossword.llm.cache import DiskCache, request_hash
from crossword.llm.client import LLMClient, LLMError, RawReply, strict_schema
from crossword.llm.ratelimit import RateLimiter


class Inner(BaseModel):
    title: str
    note: str = "x"


class Answer(BaseModel):
    value: int
    items: list[Inner] = []


SPEC = ModelSpec(provider="ollama", model="fake", max_output_tokens=50)
MESSAGES = [{"role": "user", "content": "SECRET ARTICLE TEXT"}]


@pytest.fixture
def fake(monkeypatch):
    calls, replies = [], ['{"value": 1, "items": []}']

    def provider(spec, messages, name, schema, seed):
        calls.append(seed)
        return RawReply(replies[min(len(calls), len(replies)) - 1], 10, 5)

    monkeypatch.setitem(client_module._PROVIDERS, "ollama", provider)
    return calls, replies


def test_second_call_comes_from_the_cache(tmp_path, fake):
    calls, _ = fake
    llm = LLMClient(SPEC, DiskCache(tmp_path))
    assert llm.ask(MESSAGES, Answer) == llm.ask(MESSAGES, Answer)
    assert len(calls) == 1 and llm.last_usage.cached


def test_live_mode_skips_the_cache(tmp_path, fake):
    calls, _ = fake
    llm = LLMClient(SPEC, DiskCache(tmp_path), use_cache=False)
    llm.ask(MESSAGES, Answer), llm.ask(MESSAGES, Answer)
    assert len(calls) == 2


def test_live_mode_leaves_saved_replies_alone(tmp_path, fake):
    _, replies = fake
    replies[:] = ['{"value": 1, "items": []}', '{"value": 2, "items": []}']
    LLMClient(SPEC, DiskCache(tmp_path)).ask(MESSAGES, Answer)
    assert LLMClient(SPEC, DiskCache(tmp_path), use_cache=False).ask(MESSAGES, Answer).value == 2
    assert LLMClient(SPEC, DiskCache(tmp_path)).ask(MESSAGES, Answer).value == 1


def test_cache_never_stores_the_prompt(tmp_path, fake):
    LLMClient(SPEC, DiskCache(tmp_path)).ask(MESSAGES, Answer)
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1 and "SECRET" not in files[0].read_text()


def test_bad_json_is_retried_with_a_new_seed_then_fails(tmp_path, fake):
    calls, replies = fake
    replies[:] = ["not json", '{"value": 2, "items": []}']
    assert LLMClient(SPEC, DiskCache(tmp_path)).ask(MESSAGES, Answer).value == 2
    assert calls == [7, 8]
    replies[:] = ["not json"]
    with pytest.raises(LLMError, match="3 times"):
        LLMClient(SPEC, DiskCache(tmp_path / "other")).ask(MESSAGES, Answer)


def test_missing_key_gives_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    spec = ModelSpec(provider="cerebras", model="m", max_output_tokens=10)
    with pytest.raises(LLMError, match="CEREBRAS_API_KEY is not set"):
        LLMClient(spec, DiskCache(tmp_path)).ask(MESSAGES, Answer)


@pytest.mark.parametrize("status, kind", [(401, "AuthenticationError"), (404, "NotFoundError")])
def test_a_provider_error_is_explained_without_repeating_the_key(tmp_path, monkeypatch, status, kind):
    key = "test-key-value"
    reply = httpx.MockTransport(lambda request: httpx.Response(status, json={"error": {"message": f"Wrong key {key}"}}))
    real = openai.OpenAI
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: real(**kw, http_client=httpx.Client(transport=reply)))
    monkeypatch.setenv("CEREBRAS_API_KEY", key)
    spec = ModelSpec(provider="cerebras", model="m", max_output_tokens=10)
    with pytest.raises(LLMError, match=f"{kind}, HTTP {status}") as caught:
        LLMClient(spec, DiskCache(tmp_path)).ask(MESSAGES, Answer)
    assert key not in str(caught.value)


def test_a_prompt_too_big_for_the_rate_limit_is_an_llm_error(tmp_path):
    spec = ModelSpec(provider="groq", model="m", max_output_tokens=90, tokens_per_minute=80)
    with pytest.raises(LLMError, match="split it"):
        LLMClient(spec, DiskCache(tmp_path)).ask(MESSAGES, Answer)


def test_any_setting_change_changes_the_cache_key():
    base = {"model": "a", "temperature": 0.0, "messages": MESSAGES}
    assert request_hash(base) == request_hash(json.loads(json.dumps(base)))
    assert request_hash(base) != request_hash({**base, "temperature": 0.1})


def test_strict_schema_requires_every_field_and_keeps_fields_named_title():
    schema = strict_schema(Answer)
    inner = schema["$defs"]["Inner"]
    assert schema["required"] == ["value", "items"] and schema["additionalProperties"] is False
    assert inner["required"] == ["title", "note"] and "title" in inner["properties"]


def test_strict_schema_keeps_a_field_named_default():
    class Setting(BaseModel):
        default: int = 3

    schema = strict_schema(Setting)
    assert schema["required"] == ["default"] and schema["properties"]["default"] == {"type": "integer"}


class FakeClock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def limiter(rpm, tpm):
    clock = FakeClock()
    return RateLimiter(rpm, tpm, clock=clock, sleep=clock.sleep), clock


def test_limiter_waits_for_the_request_limit():
    lim, clock = limiter(2, None)
    lim.acquire(1), lim.acquire(1)
    assert clock.slept == []
    lim.acquire(1)
    assert clock.now == 60


def test_limiter_waits_only_until_enough_tokens_free_up():
    lim, clock = limiter(None, 100)
    lim.acquire(60)
    clock.now = 10
    lim.acquire(40)
    lim.acquire(50)  # fits once the first call leaves the window at 60s
    assert clock.now == 60


def test_limiter_refuses_a_call_that_can_never_fit():
    lim, _ = limiter(5, 100)
    with pytest.raises(ValueError, match="split it"):
        lim.acquire(101)
