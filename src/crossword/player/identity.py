"""Confirms the local player model is exactly the one we pinned."""

from __future__ import annotations

import httpx

from crossword.config import PLAYER_MODEL_DIGEST, PLAYER_SPEC, ollama_host


class PlayerModelError(RuntimeError):
    pass


def verify_player_model() -> str:
    """Returns the digest, or raises if Ollama is off, the model is missing or its weights changed."""
    try:
        response = httpx.get(f"{ollama_host()}/api/tags", timeout=5)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise PlayerModelError("Ollama is not running. Start the Ollama app or run: ollama serve") from exc
    installed = {m["name"]: m["digest"] for m in response.json()["models"]}
    digest = installed.get(PLAYER_SPEC.model)
    if digest is None:
        raise PlayerModelError(f"{PLAYER_SPEC.model} is not installed. Run: ollama pull {PLAYER_SPEC.model}")
    if digest != PLAYER_MODEL_DIGEST:
        raise PlayerModelError(f"{PLAYER_SPEC.model} has different weights ({digest[:12]}) from the pinned {PLAYER_MODEL_DIGEST[:12]}")
    return digest
