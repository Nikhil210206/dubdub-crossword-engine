"""All fixed settings in one place. Training code reads this file but never changes it."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

STARTER_DIR = ROOT / "starter"
NEWS_DIR = ROOT / "data" / "news"
LLM_CACHE_DIR = ROOT / ".cache" / "llm"
NEWS_CACHE_DIR = ROOT / ".cache" / "news"
STATE_DIR = ROOT / "state"
RUNS_DIR = ROOT / "runs"
OUTPUT_DIR = ROOT / "outputs"

# --- Puzzle rules (from the brief) ---
GRID_SIZE = 9
WORDS_PER_PUZZLE = 8
MIN_ANSWER_LEN = 4  # the checker allows 3, but short answers collide with clue text
MAX_ANSWER_LEN = 9
TARGET_BAND = (5, 6)

TOPICS = ("sports", "entertainment", "current_affairs", "other")


@dataclass(frozen=True)
class Persona:
    name: str
    topic: str  # the one topic this persona reads in full
    miss_limit: int


PERSONAS = (
    Persona("sports_fan", "sports", 3),
    Persona("entertainment_fan", "entertainment", 4),
    Persona("current_affairs_fan", "current_affairs", 6),
)

# --- Dates: IST calendar days, kept strictly separate ---
NEWS_TZ = ZoneInfo("Asia/Kolkata")


def _dec(*days: int) -> tuple[date, ...]:
    return tuple(date(2026, 12, d) for d in days)


DEV_DATES = _dec(18, 19, 20, 21)
TRAIN_DATES = _dec(22, 23, 24, 26, 27)
HELDOUT_DATES = _dec(28, 29, 30)
FINAL_DATES = (date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 2))

# --- Daily corpus ---
ARTICLES_PER_TOPIC = 12
OTHER_ARTICLES = 4
MAX_ARTICLE_WORDS = 450
MIN_ARTICLE_WORDS = 120

# --- Finding answers and writing clues ---
CREATOR_READS_WORDS = 180  # from the start of each article, to fit Groq's 8,000 tokens a minute
ANSWERS_PER_TOPIC = 12
TOO_COMMON = 5.5  # wordfreq's Zipf scale: drops PEOPLE and YEAR, keeps INDIA and COURT
CLUE_WORDS_ASKED = 14
MAX_CLUE_WORDS = 18  # a good clue that runs a little over is not worth another call
MAX_SWAPS = 4  # times a word whose clues all fail may be replaced before giving up

# --- Creator's starting beliefs about solve rates ---
# Written down on 31 Dec 2026, before any puzzle was played. Never tune these on
# play results: they define the frozen baseline.
# Key: (persona reads the full article, clue level, answer is in the headline)
PRIOR_SOLVE_RATE: dict[tuple[bool, str, bool | None], float] = {
    (True, "easy", None): 0.85,
    (True, "hard", None): 0.65,
    (False, "easy", True): 0.75,
    (False, "easy", False): 0.50,
    (False, "hard", True): 0.45,
    (False, "hard", False): 0.15,
}
PRIOR_WEIGHT = 4.0  # each starting rate counts as this many observations
# All personas share one underlying model, so their results inform each other, at half weight.
BORROW_WEIGHT = 0.5

# --- Choosing a puzzle ---
LAYOUTS_PER_PUZZLE = 1_000
MIN_BEST_RATE = 0.5  # at least one persona must be this likely to solve every word
MAX_WORDS_PER_ARTICLE = 2

# --- Learning from plays ---
MAX_LESSONS = 6
MAX_LESSON_WORDS = 25
MAX_EDITS_PER_ROUND = 2  # so each change can be traced to what caused it
REFLECTION_EFFORT = "medium"  # one small call a round, and low effort drew muddled lessons on dev days

# --- Seeds ---
SUBMISSION_SEED = 0  # submitted puzzles always use this one
EVAL_SEEDS = (0, 1, 2)


# --- Models ---
@dataclass(frozen=True)
class ModelSpec:
    provider: str  # "cerebras", "groq" or "ollama"
    model: str
    max_output_tokens: int
    temperature: float = 0.0
    seed: int = 7
    options: dict = field(default_factory=dict)  # provider-specific settings
    revision: str | None = None  # exact weights, where the provider exposes them
    requests_per_minute: int | None = None
    tokens_per_minute: int | None = None


# Free-tier limits read from the providers' docs on 31 Dec 2026 and 2 Jan 2027. Each call reserves its
# full output allowance, so that must leave room for the prompt inside the per-minute limit.
# Groq also allows only 100 calls a day. Thinking counts as output, so it is kept low there.
_CREATORS = {
    "groq": ModelSpec(
        "groq", "openai/gpt-oss-120b", 3_000, options={"reasoning_effort": "low"},
        requests_per_minute=10, tokens_per_minute=8_000,
    ),
    "cerebras": ModelSpec(
        "cerebras", "gpt-oss-120b", 8_000, options={"reasoning_effort": "medium"},
        requests_per_minute=5, tokens_per_minute=30_000,
    ),
}


# Kept apart from ModelSpec, which is part of the frozen player's hash.
TOKENS_PER_DAY = {"groq": 200_000, "cerebras": 1_000_000}


def creator_spec() -> ModelSpec:
    provider = os.getenv("CREATOR_PROVIDER") or "groq"
    if provider not in _CREATORS:
        raise ValueError(f"CREATOR_PROVIDER must be one of {sorted(_CREATORS)}, not {provider!r}")
    spec = _CREATORS[provider]
    return replace(spec, model=os.getenv("CREATOR_MODEL") or spec.model)


# The player is frozen: nothing here is read from the environment. The digest pins
# the exact weights, so a silent model update is caught.
PLAYER_MODEL_DIGEST = "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"
PLAYER_SPEC = ModelSpec(
    provider="ollama",
    model="qwen3:8b",
    max_output_tokens=400,  # room for one guess per open clue
    options={"num_ctx": 16_384, "think": False},
    revision=PLAYER_MODEL_DIGEST,
)


def ollama_host() -> str:
    """Accepts what Ollama itself accepts: a full URL, host:port, or just a host."""
    host = (os.getenv("OLLAMA_HOST") or "localhost:11434").rstrip("/")
    if "://" in host:
        return host
    return f"http://{host}" if ":" in host else f"http://{host}:11434"
