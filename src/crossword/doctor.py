"""Checks that every service the project needs is ready. Never prints a key."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

import httpx
from pydantic import BaseModel

from crossword.checker import STARTER_SHA256
from crossword.config import LLM_CACHE_DIR, NEWS_TZ, STARTER_DIR, TOKENS_PER_DAY, creator_spec
from crossword.llm.client import LLMClient
from crossword.llm.ledger import used_in_last_day
from crossword.news.commoncrawl import file_start, listing_for
from crossword.player.identity import verify_player_model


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
    today = datetime.now(NEWS_TZ).date()
    with httpx.Client(timeout=20) as http:
        files = listing_for(today - timedelta(days=1), http)
    if not files:
        raise RuntimeError("the archive lists no files for this month")
    return f"reachable, newest file {max(map(file_start, files)).astimezone(NEWS_TZ):%d %b %H:%M} IST (no key needed)"


def _creator() -> str:
    spec = replace(creator_spec(), max_output_tokens=500)
    client = LLMClient(spec, use_cache=False)
    reply = client.ask([{"role": "user", "content": "What is the capital of France? Reply in JSON."}], _Ping)
    calls, tokens = used_in_last_day(LLM_CACHE_DIR, spec)
    return (
        f"{spec.model} on {spec.provider} answered {reply.capital!r} in {client.last_usage.seconds:.1f}s. "
        f"Used in the last 24 hours: {tokens:,} of {TOKENS_PER_DAY[spec.provider]:,} tokens in {calls} calls"
    )


def _player() -> str:
    return f"pinned weights found ({verify_player_model()[:12]})"


CHECKS: dict[str, Callable[[], str]] = {
    "Starter files": _starter,
    "News (Common Crawl)": _news,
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
