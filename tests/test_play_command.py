from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from crossword.checker import check_errors
from crossword.cli import app
from crossword.config import PLAYER_SPEC, ROOT, STARTER_DIR
from crossword.llm import client as client_module
from crossword.llm.cache import DiskCache
from crossword.llm.client import LLMClient, RawReply
from crossword.player import command

SAMPLE = STARTER_DIR / "sample_puzzle.json"
NEWS = ROOT / "tests" / "fixtures" / "sample_news.json"


@pytest.fixture
def run(monkeypatch, tmp_path):
    def always_pass(spec, messages, name, schema, seed):
        return RawReply(json.dumps({word_id: {"guess": "", "confidence": 0} for word_id in schema["properties"]}), 1, 1)

    monkeypatch.setitem(client_module._PROVIDERS, "ollama", always_pass)
    monkeypatch.setattr(command, "player_client", lambda use_cache: LLMClient(PLAYER_SPEC, DiskCache(tmp_path / "c"), use_cache))
    monkeypatch.setattr(command, "require_frozen_player", lambda: None)
    return lambda *args: CliRunner().invoke(app, ["play", *map(str, args)])


def test_plays_all_personas_checks_and_saves(run, tmp_path):
    out = tmp_path / "played.json"
    result = run("--puzzle", SAMPLE, "--news", NEWS, "--out", out, "--verbose")
    assert result.exit_code == 0, result.output
    assert "Official checker: PASS" in result.output
    saved = json.loads(out.read_text())
    assert check_errors(saved) == [] and [len(p["attempts"]) for p in saved["plays"]] == [3, 4, 6]
    moves = [json.loads(line) for line in (tmp_path / "played.moves.jsonl").read_text().splitlines()]
    assert len(moves) == 3 + 4 + 6 and {"persona", "confidence", "rejected"} <= set(moves[0])
    assert list(tmp_path.glob("*.json")) == [out]  # the checker is run on *.json, so only puzzles may match


@pytest.mark.parametrize(
    "args, message",
    [
        (["--persona", "chess_fan"], "unknown persona"),
        (["--persona", "sports_fan", "--out", "x.json"], "needs all three"),
        (["--out", str(SAMPLE)], "must not be the puzzle"),
    ],
)
def test_bad_options_are_explained(run, args, message):
    result = run("--puzzle", SAMPLE, "--news", NEWS, *args)
    assert result.exit_code == 1 and message in result.output


def test_missing_or_wrong_day_news_is_explained(run, tmp_path, monkeypatch):
    monkeypatch.setattr(command, "day_path", lambda day: tmp_path / f"{day}.json")
    assert "Run `fetch`" in run("--puzzle", SAMPLE).output
    other = json.loads(NEWS.read_text().replace("2026-12-30", "2026-12-18"))
    (tmp_path / "other.json").write_text(json.dumps(other))
    assert "but the news is from 2026-12-18" in run("--puzzle", SAMPLE, "--news", tmp_path / "other.json").output


def _with_clue(clue):
    puzzle = json.loads(SAMPLE.read_text())
    puzzle["words"][0]["clue"] = clue
    return json.dumps(puzzle)


@pytest.mark.parametrize(
    "text, message",
    [
        ("{oops", "is not valid JSON"),
        ("[]", "does not hold a puzzle"),
        (json.dumps({**json.loads(SAMPLE.read_text()), "note": "x"}), "note"),
        (_with_clue("Preview starring an actor"), "contains ACTOR"),
    ],
)
def test_bad_puzzle_files_are_explained(run, tmp_path, text, message):
    (tmp_path / "bad.json").write_text(text)
    result = run("--puzzle", tmp_path / "bad.json", "--news", NEWS)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert message in result.output


def test_nothing_is_ever_saved_into_the_starter_folder(run, tmp_path, monkeypatch):
    starter = tmp_path / "starter"
    starter.mkdir()
    monkeypatch.setattr(command, "STARTER_DIR", starter)
    result = run("--puzzle", SAMPLE, "--news", NEWS, "--out", starter / "sub" / "x.json")
    assert result.exit_code == 1 and "starter/" in result.output and not list(starter.iterdir())


def test_an_invalid_puzzle_is_never_played(run, tmp_path):
    bad = json.loads(SAMPLE.read_text())
    bad["words"][0]["clue"] = "The trailer itself"
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    result = run("--puzzle", tmp_path / "bad.json", "--news", NEWS)
    assert result.exit_code == 1 and "clue contains the answer" in result.output
