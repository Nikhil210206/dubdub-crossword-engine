"""Checks that every service the project needs is ready. Never prints a key."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass, replace

import httpx
from pydantic import BaseModel

from crossword.checker import STARTER_SHA256
from crossword.config import STARTER_DIR, creator_spec
from crossword.llm.client import LLMClient
from crossword.player.identity import verify_player_model

NEWS_USAGE_URL = "https://eventregistry.org/api/v1/usage"


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


class _Ping(BaseModel):
    capital: str


def _starter() -> str:
    changed = [
        name for name, expected in STARTER_SHA256.items()
        if hashlib.sha256((STARTER_DIR / name).read_bytes()).hexdigest() != expected
    ]
    if changed:
        raise RuntimeError(f"modified: {', '.join(changed)}")
    return "original files, unmodified"


def _news() -> str:
    key = os.getenv("NEWSAPI_AI_KEY")
    if not key:
        raise RuntimeError("NEWSAPI_AI_KEY is not set. Add it to .env")
    # Sent in the body, so the key never appears in a URL or an error message.
    response = httpx.post(NEWS_USAGE_URL, json={"apiKey": key}, timeout=20)
    is_json = response.headers.get("content-type", "").startswith("application/json")
    data = response.json() if is_json else None
    if response.status_code != 200 or not isinstance(data, dict) or "error" in data:
        raise RuntimeError(f"key rejected (HTTP {response.status_code})")
    counts = ", ".join(f"{k} {v}" for k, v in data.items() if isinstance(v, (int, float)) and not isinstance(v, bool))
    return f"key works ({counts or 'no usage figures returned'})"


def _creator() -> str:
    spec = replace(creator_spec(), max_output_tokens=500)
    client = LLMClient(spec, use_cache=False)
    reply = client.ask([{"role": "user", "content": "What is the capital of France? Reply in JSON."}], _Ping)
    return f"{spec.model} on {spec.provider} answered {reply.capital!r} in {client.last_usage.seconds:.1f}s"


def _player() -> str:
    return f"pinned weights found ({verify_player_model()[:12]})"


CHECKS: dict[str, Callable[[], str]] = {
    "Starter files": _starter,
    "News (NewsAPI.ai)": _news,
    "Creator model": _creator,
    "Player model": _player,
}


def run_checks() -> list[Check]:
    results = []
    for name, check in CHECKS.items():
        try:
            results.append(Check(name, True, check()))
        except Exception as exc:  # report every problem in one go instead of stopping at the first
            results.append(Check(name, False, _redact(str(exc))))
    return results


def _redact(text: str) -> str:
    for name, value in os.environ.items():
        if name.endswith("_KEY") and value:
            text = text.replace(value, "[hidden]")
    return text
