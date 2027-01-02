from __future__ import annotations

import json

import httpx
import openai
import pytest
from pydantic import BaseModel

from crossword.config import ModelSpec
from crossword.llm import client as client_module
from crossword.llm import ledger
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


def groq(tmp_path, monkeypatch, *replies, **changes):
    """A client whose provider answers with these (status, headers, body) replies in turn. Returns the waits too."""
    left, waits = list(replies), []
    transport = httpx.MockTransport(lambda request: httpx.Response(left[0][0], headers=left[0][1], json=left.pop(0)[2]))
    real = openai.OpenAI
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: real(**kw | {"max_retries": 0}, http_client=httpx.Client(transport=transport)))
    monkeypatch.setattr(client_module.time, "sleep", waits.append)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    spec = ModelSpec(provider="groq", model="m", max_output_tokens=50, **changes)
    return LLMClient(spec, DiskCache(tmp_path)), waits


def good(text='{"value": 5, "items": []}', finish="stop"):
    choice = {"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text}}
    usage = {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42}
    return 200, {}, {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [choice], "usage": usage}


def busy(seconds):
    return 429, {"retry-after": str(seconds)}, {"error": {"message": "org_secret is over its limit"}}


def test_a_used_up_limit_is_waited_out(tmp_path, monkeypatch):
    llm, waits = groq(tmp_path, monkeypatch, busy(7), busy(600), good())
    assert llm.ask(MESSAGES, Answer).value == 5 and waits == [8, 601]


def test_a_very_long_wait_stops_with_a_clear_message(tmp_path, monkeypatch):
    llm, waits = groq(tmp_path, monkeypatch, busy(9000), busy(9000))
    with pytest.raises(LLMError, match="carries on from here") as caught:
        llm.ask(MESSAGES, Answer)
    assert waits == [9001] and "org_secret" not in str(caught.value)


def test_cut_off_or_badly_formed_answers_get_another_try(tmp_path, monkeypatch):
    bad_json = (400, {}, {"error": {"message": "x", "code": "json_validate_failed"}})
    llm, _ = groq(tmp_path, monkeypatch, good('{"value"', "length"), bad_json, good())
    assert llm.ask(MESSAGES, Answer).value == 5


@pytest.mark.parametrize("broken, works", [(5, True), (6, False)])
def test_a_hosted_model_gets_six_tries(tmp_path, monkeypatch, broken, works):
    llm, _ = groq(tmp_path, monkeypatch, *[good('{"value"', "length")] * broken, good())
    if works:
        assert llm.ask(MESSAGES, Answer).value == 5
    else:
        with pytest.raises(LLMError, match="6 times"):
            llm.ask(MESSAGES, Answer)


def test_the_frozen_player_keeps_its_three_tries(tmp_path):
    assert LLMClient(SPEC, DiskCache(tmp_path)).attempts == client_module.MAX_ATTEMPTS == 3


def test_the_minute_limit_counts_what_a_call_really_used(tmp_path, monkeypatch):
    llm, _ = groq(tmp_path, monkeypatch, good(), tokens_per_minute=100)
    llm.ask(MESSAGES, Answer)
    assert [tokens for _, tokens in llm.limiter._calls] == [42]


def test_usage_is_counted_but_not_for_saved_replies(tmp_path, monkeypatch):
    llm, _ = groq(tmp_path, monkeypatch, good(), good())
    llm.ask(MESSAGES, Answer), llm.ask(MESSAGES, Answer)
    assert ledger.used_in_last_day(tmp_path, llm.spec) == (1, 42)
    real = ledger.time.time()
    monkeypatch.setattr(ledger.time, "time", lambda: real + ledger.DAY_SECONDS + 1)
    assert ledger.used_in_last_day(tmp_path, llm.spec) == (0, 0)
    assert "SECRET" not in (tmp_path / "usage.jsonl").read_text()


def test_a_variant_shares_the_limits_and_keeps_the_original_settings(tmp_path, monkeypatch):
    client, _ = groq(tmp_path, monkeypatch, good())
    before = dict(client.spec.options)
    harder = client.variant(reasoning_effort="medium")
    assert harder.spec.options["reasoning_effort"] == "medium" and client.spec.options == before
    assert harder.limiter is client.limiter and harder.cache is client.cache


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


def test_a_call_that_used_less_than_it_reserved_frees_the_rest():
    lim, clock = limiter(None, 100)
    lim.acquire(90)
    lim.settle(20)
    lim.acquire(80)
    assert clock.slept == []
