"""Counts what each hosted model has used, because free tiers also have a daily limit."""

from __future__ import annotations

import json
import time
from pathlib import Path

from crossword.config import TOKENS_PER_DAY, ModelSpec

DAY_SECONDS = 24 * 3600
_FILE = "usage.jsonl"


def record(folder: Path, spec: ModelSpec, prompt_tokens: int, output_tokens: int) -> None:
    if spec.provider not in TOKENS_PER_DAY:  # the local player has no limit
        return
    folder.mkdir(parents=True, exist_ok=True)
    line = {"time": time.time(), "model": f"{spec.provider}/{spec.model}", "prompt": prompt_tokens, "output": output_tokens}
    with (folder / _FILE).open("a", encoding="utf-8") as out:
        out.write(json.dumps(line) + "\n")


def used_in_last_day(folder: Path, spec: ModelSpec) -> tuple[int, int]:
    """(calls, tokens) this project has used. The provider may count slightly differently."""
    try:
        lines = [json.loads(line) for line in (folder / _FILE).read_text(encoding="utf-8").splitlines()]
    except FileNotFoundError:
        return 0, 0
    name = f"{spec.provider}/{spec.model}"
    recent = [x for x in lines if x["model"] == name and x["time"] > time.time() - DAY_SECONDS]
    return len(recent), sum(x["prompt"] + x["output"] for x in recent)
