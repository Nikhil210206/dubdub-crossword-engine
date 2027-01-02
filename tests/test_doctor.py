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

    monkeypatch.setenv("CEREBRAS_API_KEY", SECRET)
    monkeypatch.setattr(doctor, "CHECKS", {"Creator": leaky})
    (result,) = doctor.run_checks()
    assert not result.ok and SECRET not in result.detail


def test_news_check_needs_no_key_and_shows_how_fresh_the_archive_is(monkeypatch):
    files = [f"crawl-data/CC-NEWS/2026/12/CC-NEWS-{stamp}-00001.warc.gz" for stamp in ("20261218120000", "20261218060000")]
    monkeypatch.setattr(doctor, "listing_for", lambda day, http: files)
    assert doctor._news() == "reachable, newest file 18 Dec 17:30 IST (no key needed)"
    monkeypatch.setattr(doctor, "listing_for", lambda day, http: [])
    with pytest.raises(RuntimeError, match="no files"):
        doctor._news()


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
