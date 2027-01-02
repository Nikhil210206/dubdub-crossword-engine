"""One small client for every LLM call: JSON output, retries, rate limits and a disk cache."""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TypeVar

import httpx
import openai
from pydantic import BaseModel, ValidationError

from crossword.config import LLM_CACHE_DIR, ModelSpec, ollama_host
from crossword.llm import ledger
from crossword.llm.cache import DiskCache, request_hash
from crossword.llm.ratelimit import RateLimiter

T = TypeVar("T", bound=BaseModel)
Message = dict[str, str]

MAX_ATTEMPTS = 3  # part of the frozen player's hash
HOSTED_ATTEMPTS = 6  # one broken reply too many would stop an unattended run
MAX_LIMIT_WAIT = 3 * 3600.0  # seconds one call may wait for a provider's limit to free up, for overnight runs
CHARS_PER_TOKEN = 3.5  # deliberately low, so token estimates err on the high side
_COMPAT_ENDPOINTS = {
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
}


class LLMError(RuntimeError):
    pass


class InvalidOutputError(LLMError):
    """The model answered, but never with JSON we can use."""


class _BadReply(Exception):
    """One unusable answer. Another seed may do better."""


@dataclass(frozen=True)
class RawReply:
    text: str
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Usage:
    prompt_hash: str
    prompt_tokens: int
    output_tokens: int
    cached: bool
    seconds: float


def strict_schema(model: type[BaseModel]) -> dict:
    """JSON schema with every field required and no extras, as strict modes demand."""

    def tidy(node, names: bool = False):
        if isinstance(node, dict):
            if names:  # the keys here are field names, so "title" and "default" are kept
                return {k: tidy(v) for k, v in node.items()}
            node = {k: tidy(v, k in ("properties", "$defs")) for k, v in node.items() if k not in ("title", "default")}
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            return node
        return [tidy(v) for v in node] if isinstance(node, list) else node

    return tidy(copy.deepcopy(model.model_json_schema()))


def estimate_tokens(messages: list[Message]) -> int:
    return int(sum(len(m["content"]) for m in messages) / CHARS_PER_TOKEN) + 1


def _call_compat(spec: ModelSpec, messages: list[Message], name: str, schema: dict, seed: int) -> RawReply:
    base_url, key_name = _COMPAT_ENDPOINTS[spec.provider]
    api_key = os.getenv(key_name)
    if not api_key:
        raise LLMError(f"{key_name} is not set. Add it to .env")
    client = openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=2, timeout=180)
    try:
        reply = _when_allowed(
            spec,
            client.chat.completions.create,
            model=spec.model,
            messages=messages,
            temperature=spec.temperature,
            seed=seed,
            max_completion_tokens=spec.max_output_tokens,
            response_format={"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
            **spec.options,
        )
    except openai.BadRequestError as exc:
        if exc.code == "json_validate_failed":
            raise _BadReply("its JSON did not match the schema") from None
        raise _explained(spec, exc) from None
    except openai.OpenAIError as exc:
        raise _explained(spec, exc) from None
    if reply.choices[0].finish_reason == "length":
        raise _BadReply(f"it ran out of output tokens ({spec.max_output_tokens})")
    return RawReply(reply.choices[0].message.content or "", reply.usage.prompt_tokens, reply.usage.completion_tokens)


def _explained(spec: ModelSpec, exc: openai.OpenAIError) -> LLMError:
    """Type and status only: a provider's own message can repeat part of the key."""
    status = getattr(exc, "status_code", None)
    reason = type(exc).__name__ + (f", HTTP {status}" if status else "")
    return LLMError(f"{spec.provider} call to {spec.model} failed ({reason})")


def _when_allowed(spec: ModelSpec, call: Callable, **request):
    """Waits as long as the provider asks when a limit is used up, so an unattended run carries on by itself."""
    waited = 0.0
    while True:
        try:
            return call(**request)
        except openai.RateLimitError as exc:
            try:
                wait = float(exc.response.headers.get("retry-after", 60)) + 1
            except ValueError:
                wait = 61.0
            if waited + wait > MAX_LIMIT_WAIT:
                raise LLMError(
                    f"{spec.provider}'s limit for {spec.model} is used up for about {wait / 60:.0f} more minutes. "
                    "Finished calls are saved, so running the same command later carries on from here"
                ) from None
            if wait > 30:
                print(f"Waiting {wait / 60:.1f} min for {spec.provider}'s limit...", file=sys.stderr, flush=True)
            time.sleep(wait)
            waited += wait


def ollama_body(spec: ModelSpec, messages: list[Message], schema: dict, seed: int) -> dict:
    """The exact request sent to Ollama. It is part of the player's frozen hash."""
    options = dict(spec.options)
    think = options.pop("think", False)
    return {
        "model": spec.model,
        "messages": messages,
        "stream": False,
        "think": think,
        "truncate": False,  # fail loudly instead of silently dropping part of the prompt
        "format": schema,
        "keep_alive": "30m",
        "options": {**options, "temperature": spec.temperature, "seed": seed, "num_predict": spec.max_output_tokens},
    }


def _call_ollama(spec: ModelSpec, messages: list[Message], name: str, schema: dict, seed: int) -> RawReply:
    try:
        response = httpx.post(f"{ollama_host()}/api/chat", json=ollama_body(spec, messages, schema, seed), timeout=600)
    except httpx.HTTPError as exc:
        raise LLMError(f"Ollama did not answer ({type(exc).__name__}). Is it running?") from exc
    if response.status_code != 200:
        raise LLMError(f"Ollama returned {response.status_code}: {response.text[:200]}")
    data = response.json()
    return RawReply(data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0))


_PROVIDERS: dict[str, Callable[..., RawReply]] = {
    "cerebras": _call_compat,
    "groq": _call_compat,
    "ollama": _call_ollama,
}


class LLMClient:
    """Returns validated objects. `use_cache=False` neither reads nor changes saved replies (for live demos).

    `preflight` runs once, just before the first real call. Cached runs never need it.
    """

    def __init__(
        self,
        spec: ModelSpec,
        cache: DiskCache | None = None,
        use_cache: bool = True,
        preflight: Callable[[], object] | None = None,
    ):
        self.spec = spec
        self.cache = cache or DiskCache(LLM_CACHE_DIR)
        self.use_cache = use_cache
        self.limiter = RateLimiter(spec.requests_per_minute, spec.tokens_per_minute)
        self.attempts = MAX_ATTEMPTS if spec.provider == "ollama" else HOSTED_ATTEMPTS
        self.last_usage: Usage | None = None
        self._preflight = preflight

    def variant(self, **options) -> LLMClient:
        """The same model with other settings. They share one limiter, because the provider counts them together."""
        other = LLMClient(replace(self.spec, options=self.spec.options | options), self.cache, self.use_cache)
        other.limiter = self.limiter
        return other

    def ask(self, messages: list[Message], output: type[T]) -> T:
        self.last_usage = None  # never report an earlier call's cost if this one fails
        schema = strict_schema(output)
        key = request_hash(
            {
                "provider": self.spec.provider,
                "model": self.spec.model,
                "messages": messages,
                "schema": schema,
                "temperature": self.spec.temperature,
                "seed": self.spec.seed,
                "max_output_tokens": self.spec.max_output_tokens,
                "options": self.spec.options,
                "revision": self.spec.revision,
            }
        )
        if self.use_cache and (hit := self.cache.get(key)):
            self.last_usage = Usage(key, hit["prompt_tokens"], hit["output_tokens"], True, 0.0)
            return output.model_validate_json(hit["output"])

        if self._preflight:
            self._preflight()
            self._preflight = None
        started = time.monotonic()
        parsed, reply = self._ask_provider(messages, output, schema)
        self.last_usage = Usage(key, reply.prompt_tokens, reply.output_tokens, False, time.monotonic() - started)
        if self.use_cache:
            entry = {
                "model": self.spec.model,
                "output": reply.text,
                "prompt_tokens": reply.prompt_tokens,
                "output_tokens": reply.output_tokens,
            }
            self.cache.put(key, entry)
        return parsed

    def _ask_provider(self, messages: list[Message], output: type[T], schema: dict) -> tuple[T, RawReply]:
        call = _PROVIDERS[self.spec.provider]
        problem: Exception | None = None
        for attempt in range(self.attempts):
            try:
                self.limiter.acquire(estimate_tokens(messages) + self.spec.max_output_tokens)
            except ValueError as exc:
                raise LLMError(f"{self.spec.provider}: {exc}") from exc
            # At temperature 0 the same seed would repeat the same bad output, so step it.
            try:
                reply = call(self.spec, messages, output.__name__, schema, self.spec.seed + attempt)
            except _BadReply as exc:
                problem = exc
                continue
            self.limiter.settle(reply.prompt_tokens + reply.output_tokens)
            ledger.record(self.cache.root, self.spec, reply.prompt_tokens, reply.output_tokens)
            try:
                return output.model_validate_json(reply.text), reply
            except (ValidationError, json.JSONDecodeError) as exc:
                problem = exc
        raise InvalidOutputError(f"{self.spec.model} gave no usable answer {self.attempts} times: {problem}")
