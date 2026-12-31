from __future__ import annotations

import httpx
import pytest

from crossword import doctor
from crossword.player import identity

SECRET = "sk-very-secret-value"


def fake_response(status: int, body: dict):
    return lambda *a, **k: httpx.Response(status, json=body, request=httpx.Request("GET", "http://test"))


def test_keys_are_never_shown(monkeypatch):
    def leaky() -> str:
        raise RuntimeError(f"bad key {SECRET}")

    monkeypatch.setenv("NEWSAPI_AI_KEY", SECRET)
    monkeypatch.setattr(doctor, "CHECKS", {"News": leaky})
    (result,) = doctor.run_checks()
    assert not result.ok and SECRET not in result.detail


def test_news_check_reports_missing_and_rejected_keys(monkeypatch):
    monkeypatch.delenv("NEWSAPI_AI_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        doctor._news()
    monkeypatch.setenv("NEWSAPI_AI_KEY", SECRET)
    for reply in ({"error": f"invalid {SECRET}"}, f"not a valid key: {SECRET}"):
        monkeypatch.setattr(httpx, "post", fake_response(200, reply))
        with pytest.raises(RuntimeError, match="key rejected") as info:
            doctor._news()
        assert SECRET not in str(info.value)
    monkeypatch.setattr(httpx, "post", fake_response(200, {"availableTokens": 2000}))
    assert doctor._news() == "key works (availableTokens 2000)"


@pytest.mark.parametrize(
    "models, message",
    [([], "not installed"), ([{"name": "qwen3:8b", "digest": "0" * 64}], "different weights")],
)
def test_wrong_player_model_is_refused(monkeypatch, models, message):
    monkeypatch.setattr(httpx, "get", fake_response(200, {"models": models}))
    with pytest.raises(identity.PlayerModelError, match=message):
        identity.verify_player_model()


def test_pinned_player_model_is_accepted(monkeypatch):
    body = {"models": [{"name": "qwen3:8b", "digest": identity.PLAYER_MODEL_DIGEST}]}
    monkeypatch.setattr(httpx, "get", fake_response(200, body))
    assert identity.verify_player_model() == identity.PLAYER_MODEL_DIGEST
