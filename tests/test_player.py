"""The persona loop, with a fake model. No LLM is called here."""

from __future__ import annotations

import json
import re

import pytest

from crossword.checker import check_errors
from crossword.config import PERSONAS, PLAYER_SPEC, ROOT
from crossword.llm import client as client_module
from crossword.llm.cache import DiskCache
from crossword.llm.client import LLMClient, RawReply
from crossword.models import Puzzle
from crossword.news.corpus import load_day
from crossword.player.engine import Game, LeakError
from crossword.player.fingerprint import FROZEN_FINGERPRINT, player_fingerprint
from crossword.player.persona import Guess, PersonaPlayer, choose_clue, play_all
from crossword.player.prompts import puzzle_prompt, reading_prompt

SPORTS, ENTERTAINMENT, CURRENT = PERSONAS


@pytest.fixture
def day():
    return load_day(ROOT / "tests" / "fixtures" / "sample_news.json")


@pytest.fixture
def puzzle(sample):
    return Puzzle.model_validate(sample)


@pytest.fixture
def model(monkeypatch, tmp_path):
    """A fake model. `model.brain(clue_lines, call_number)` returns the one (word, guess) it is sure of."""

    class Fake:
        def __init__(self):
            self.messages = []
            self.brain = lambda clues, n: (clues[0][0], "")
            self.extra = {}
            self.on_call = lambda puzzle_part: None

        def __call__(self, spec, messages, name, schema, seed):
            self.messages.append(messages)
            self.on_call(messages[-1]["content"])
            clues = re.findall(r"^(\d+[AD]) \| (\d+) letters \| ([A-Z_ ]+) \| (.+)$", messages[-1]["content"], re.M)
            word, guess = self.brain(clues, len(self.messages))
            reply = {c[0]: {"guess": "", "confidence": 0} for c in clues} | self.extra
            return RawReply(json.dumps(reply | {word: {"guess": guess, "confidence": 80}}), 1, 1)

        def client(self):
            return LLMClient(PLAYER_SPEC, DiskCache(tmp_path), use_cache=False)

    fake = Fake()
    monkeypatch.setitem(client_module._PROVIDERS, "ollama", fake)
    return fake


def letters(text: str) -> str:
    return re.sub(r"[^A-Z]", "", text.upper())


# --- What each persona has read ---


@pytest.mark.parametrize("persona", PERSONAS, ids=lambda p: p.name)
def test_full_text_only_for_the_personas_own_topic(day, persona):
    text = reading_prompt(persona, day.articles)
    for article in day.articles:
        assert article.title in text
        assert (article.body in text) == (article.topic == persona.topic)


def test_long_articles_are_trimmed(day):
    long = day.articles[4].model_copy(update={"body": " ".join(f"w{i}" for i in range(900))})
    text = reading_prompt(SPORTS, [long])
    assert "w449" in text and "w450" not in text


# --- No answers, no memory ---


def test_no_unsolved_answer_ever_appears_in_the_puzzle_part(day, puzzle, model):
    answers = {w.id: w.answer for w in puzzle.words}
    model.brain = lambda clues, n: (clues[-1][0], answers[clues[-1][0]])
    solved = set()

    def check(puzzle_part):
        for word_id, answer in answers.items():
            assert word_id in solved or answer not in letters(puzzle_part)

    model.on_call = check
    for persona in PERSONAS:
        model.messages.clear(), solved.clear()
        PersonaPlayer(persona, model.client()).play(
            puzzle.words, day.articles, lambda move, game: solved.update(game.solved)
        )
        assert len(model.messages) >= 4 and len(solved) >= 4  # the check really ran with letters filled in


def test_only_clues_with_new_letters_are_asked_again(day, puzzle, model):
    model.brain = lambda clues, n: ("1D", "TRAILER") if n == 1 else (clues[0][0], "")
    PersonaPlayer(CURRENT, model.client()).play(puzzle.words, day.articles)
    asked = [re.findall(r"^(\d+[AD]) \|", m[-1]["content"], re.M) for m in model.messages]
    assert asked == [[w.id for w in puzzle.words], ["3A"]]  # TRAILER only crosses ALBUM


def test_a_clue_that_gives_away_another_answer_is_refused(day, puzzle, model):
    words = [puzzle.words[0].model_copy(update={"clue": "Preview starring an actor"}), *puzzle.words[1:]]
    with pytest.raises(LeakError, match="ACTOR"):
        PersonaPlayer(SPORTS, model.client()).play(words, day.articles)
    assert model.messages == []


def test_nothing_carries_over_between_puzzles(day, puzzle, model):
    player = PersonaPlayer(CURRENT, model.client())
    player.play(puzzle.words, day.articles)
    first, model.messages = model.messages, []
    player.play(puzzle.words, day.articles)
    assert model.messages == first


def test_the_reading_comes_first_and_never_changes_within_a_game(day, puzzle, model):
    PersonaPlayer(CURRENT, model.client()).play(puzzle.words, day.articles)
    systems = {m[0]["content"] for m in model.messages}
    assert len(systems) == 1 and all(m[0]["role"] == "system" for m in model.messages)


# --- Handling guesses ---


def test_the_surest_guess_that_fits_is_played_first(puzzle):
    view = Game(puzzle.words, 3).view()
    guesses = {c.id: Guess(guess="", confidence=0) for c in view.clues}
    guesses["8A"] = Guess(guess="SINGERS", confidence=100)  # too long
    assert choose_clue(view, guesses).id == "8A"  # nothing fits, so take the surest and retry it
    guesses["7A"] = Guess(guess="ACTOR", confidence=40)
    guesses["3A"] = Guess(guess="ALBUM", confidence=70)
    guesses["2D"] = Guess(guess="WICKET", confidence=70)
    assert choose_clue(view, guesses).id == "2D"  # tie with 3A: the first listed wins
    assert choose_clue(view, {c.id: Guess(guess="", confidence=99) for c in view.clues}).id == "1D"


def test_messy_guesses_are_cleaned(day, puzzle, model):
    model.brain = lambda clues, n: ("1D", " Trail-er. ") if n == 1 else (clues[0][0], "")
    play, moves = PersonaPlayer(SPORTS, model.client()).play(puzzle.words, day.articles)
    assert play.attempts[0].guess == "TRAILER" and moves[0].correct


def test_an_illegal_guess_gets_one_retry_that_explains_the_problem(day, puzzle, model):
    model.brain = lambda clues, n: ("1D", "PREVIEWS" if n == 1 else "TRAILER") if n <= 2 else (clues[0][0], "")
    play, moves = PersonaPlayer(SPORTS, model.client()).play(puzzle.words, day.articles)
    assert play.attempts[0].model_dump() == {"word": "1D", "guess": "TRAILER"}
    assert moves[0].rejected == ["PREVIEWS"]
    assert "PREVIEWS" in model.messages[1][-1]["content"] and "8 letters" in model.messages[1][-1]["content"]


def test_two_illegal_guesses_become_an_empty_guess(day, puzzle, model):
    model.brain = lambda clues, n: ("1D", "PREVIEWS") if n <= 2 else (clues[0][0], "")
    play, moves = PersonaPlayer(SPORTS, model.client()).play(puzzle.words, day.articles)
    assert play.attempts[0].model_dump() == {"word": "1D", "guess": ""}
    assert moves[0].rejected == ["PREVIEWS", "PREVIEWS"] and not moves[0].correct


def test_unusable_model_output_is_a_miss_not_a_crash(day, puzzle, model, monkeypatch):
    monkeypatch.setitem(client_module._PROVIDERS, "ollama", lambda *a: RawReply("{{{", 1, 1))
    play, _ = PersonaPlayer(SPORTS, model.client()).play(puzzle.words, day.articles)
    assert [a.guess for a in play.attempts] == ["", "", ""] and play.gave_up


def test_play_all_returns_a_puzzle_that_passes_the_checker(day, puzzle, model):
    answers = {w.id: w.answer for w in puzzle.words}
    model.brain = lambda clues, n: (clues[0][0], answers[clues[0][0]] if n % 3 else "")
    played, moves = play_all(puzzle, day.articles, model.client())
    assert check_errors(played.to_json_dict()) == []
    assert [p.persona for p in played.plays] == [p.name for p in PERSONAS] == list(moves)
    assert played.words == puzzle.words and played.grid == puzzle.grid


# --- Frozen ---


def test_the_player_is_frozen():
    """If this fails, the player changed. Only re-pin it on dev days, before the official run."""
    assert player_fingerprint() == FROZEN_FINGERPRINT


def test_the_fingerprint_notices_prompt_and_setting_changes(monkeypatch):
    from dataclasses import replace

    from crossword.player import fingerprint, prompts

    before = player_fingerprint()
    monkeypatch.setattr(fingerprint, "PLAYER_SPEC", replace(PLAYER_SPEC, temperature=0.1))
    assert player_fingerprint() != before
    monkeypatch.undo()
    monkeypatch.setattr(prompts, "PUZZLE_TEMPLATE", prompts.PUZZLE_TEMPLATE + " ")
    assert player_fingerprint() != before
    monkeypatch.undo()
    with monkeypatch.context() as patch:
        patch.setattr(fingerprint, "ollama_body", lambda *args: {"truncate": True})
        assert player_fingerprint() != before
    monkeypatch.setattr(fingerprint, "_source_hashes", lambda: {"persona.py": "edited"})
    assert player_fingerprint() != before


def test_the_puzzle_prompt_shows_length_and_known_letters(puzzle):
    game = Game(puzzle.words, 3)
    game.attempt("1D", "TRAILER")
    assert "3A | 5 letters | A _ _ _ _ | Surprise midnight release" in puzzle_prompt(game.view())
