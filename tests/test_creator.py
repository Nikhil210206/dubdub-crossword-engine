"""Finding answers, writing clues and assembling a puzzle. The model is replaced by canned replies."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache

import pytest
from typer.testing import CliRunner

from crossword.checker import PuzzleRejected, check_errors, stub_plays
from crossword.cli import app
from crossword.config import CREATOR_READS_WORDS, PERSONAS, creator_spec
from crossword.llm.client import estimate_tokens
from crossword.creator import make
from crossword.creator.candidates import Picks, candidate_messages, find_candidates, fitting_messages, mentions, same_family
from crossword.creator.clues import PASSAGE_WORDS, ClueSheet, TwoParts, ClueWriter, Job, clue_messages, passage, problem_with, tidy
from crossword.creator.grid import build_layouts
from crossword.creator.optimise import NoPuzzleError
from crossword.creator.player_model import PlayerModel
from crossword.models import Article, Candidate
from crossword.news.corpus import DayNews

DAY = "2026-12-18"


def article(number: int, topic: str, title: str, body: str) -> Article:
    return Article(
        id=f"{topic}-{number:02}", topic=topic, title=title, url="https://example.com/a", source="Mint", published_date=DAY, body=body
    )


NEWS = DayNews(
    news_date=DAY,
    articles=[
        article(1, "sports", "Kohli breaks record in Perth", "India won in Perth. Virat Kohli’s 17,000 runs came in 312 innings. Bumrah took five wickets. People cheered. Few people expected ten wickets. Smith watched, and Bumrah waved."),
        article(2, "sports", "Mbappé rested for the final", "The forward will sit out. Mbappé has a sore knee."),
        article(1, "entertainment", "Dhurandhar trailer is out", "The Dhurandhar trailer broke a record. Singh plays a spy."),
        article(1, "current_affairs", "Lupin sells its unit in Brazil", "Lupin sold the unit. Kohli was at the event. A court in Perth agreed. Perth is far."),
        article(1, "other", "Delhi fog holds up Bumrah", "Bumrah was stuck in fog. Bumrah waited."),
    ],
)


class FakeModel:
    """Answers each kind of request with the next canned reply, and keeps every prompt it was sent."""

    spec = creator_spec()

    def __init__(self, picks=(), sheets=()):
        self.replies = {Picks: list(picks), ClueSheet: list(sheets)}
        self.prompts: list[str] = []

    def ask(self, messages, output):
        self.prompts.append(messages[0]["content"])
        reply = self.replies[output].pop(0)
        return output.model_validate(reply(self.prompts[-1]) if callable(reply) else reply)


def picks(*pairs) -> dict:
    return {"answers": [{"story": story, "answer": answer} for story, answer in pairs]}


# --- Answers ---


def find(*sports) -> tuple[dict[str, Candidate], dict[str, str]]:
    found = find_candidates(NEWS, FakeModel([picks(*sports), picks((1, "Dhurandhar"), (1, "TRAILER")), picks((1, "Lupin"))]))
    return {c.answer: c for c in found.candidates}, found.dropped


def test_answers_get_their_story_sentence_and_headline_flag_from_code():
    good, _ = find((1, "Kohli"), (1, "BUMRAH"), (1, "WICKETS"), (2, "MBAPPE"))
    assert good["KOHLI"].evidence == "Virat Kohli’s 17,000 runs came in 312 innings." and good["KOHLI"].in_headline
    assert good["WICKETS"].article_id == "sports-01" and not good["WICKETS"].in_headline
    assert good["BUMRAH"].in_headline  # in another story's headline, which every reader saw
    assert good["MBAPPE"].in_headline and "Mbappé" in good["MBAPPE"].evidence
    assert good["TRAILER"].topic == "entertainment" and all(c.clues == {} for c in good.values())
    assert good["KOHLI"].part_of_name and not good["WICKETS"].part_of_name  # "Virat Kohli"


@pytest.mark.parametrize(
    "pick, why",
    [
        ((1, "ROHIT"), "not in its story"),
        ((2, "KOHLI"), "not in its story"),
        ((1, "WICKET"), "not in its story"),  # the story says "wickets"
        ((9, "KOHLI"), "no such story"),
        ((0, "KOHLI"), "no such story"),
        ((1, "FIVE WICKETS"), "not a single word"),
        ((1, "17000"), "not a single word"),
        ((1, "WON"), "not 4 to 9 letters"),
        ((1, "PEOPLE"), "too common"),
        ((1, "SMITH"), "only mentioned in passing"),
        ((1, "PERTH"), "another topic"),  # mentioned twice in a current affairs story
    ],
)
def test_unusable_answers_are_dropped_with_a_reason(pick, why):
    good, dropped = find(pick)
    assert pick[1] not in good and why in dropped[pick[1]]


def test_a_passing_mention_in_another_topic_is_fine():
    assert "KOHLI" in find((1, "KOHLI"))[0]


def test_near_twins_are_not_both_kept():
    good, dropped = find((1, "RECORD"), (1, "RECORD"))
    assert "RECORD" in good and dropped["RECORD"] == "too close to another answer"
    assert same_family("election", "ELECTED") and same_family("India", "INDIAN")
    assert not same_family("century", "CENTRAL") and not same_family("Smith", "SMOKE")


def test_whole_words_only():
    assert mentions("Transport for sport, SPORT's best", "SPORT") == 2


def test_the_model_reads_only_the_start_of_each_story():
    long = article(1, "sports", "Title {{count}}", " ".join(f"w{i}" for i in range(450)))
    text = candidate_messages("sports", [long])[0]["content"]
    assert f"w{CREATOR_READS_WORDS - 1}" in text and f"w{CREATOR_READS_WORDS}" not in text
    assert "Title {{count}}" in text  # an article can never rewrite the instructions


def test_a_day_of_long_stories_is_trimmed_to_fit_one_call():
    spec = replace(creator_spec(), tokens_per_minute=8000, max_output_tokens=3000)
    short = [article(n, "sports", "Title", "word " * 450) for n in range(12)]
    long = [article(n, "sports", "Title", "extraordinarily " * 450) for n in range(12)]
    assert estimate_tokens(candidate_messages("sports", long)) + 3000 > 8000
    assert estimate_tokens(fitting_messages("sports", long, spec)) + 3000 <= 8000
    assert fitting_messages("sports", short, spec) == candidate_messages("sports", short)


# --- Clues ---

SPORTS = NEWS.articles[0]
KOHLI = Job(Candidate(answer="KOHLI", topic="sports", article_id="sports-01", evidence="x", in_headline=True), "easy", SPORTS)
BUMRAH = Job(Candidate(answer="BUMRAH", topic="sports", article_id="sports-01", evidence="x", in_headline=False), "hard", SPORTS)


@pytest.mark.parametrize(
    "clue, why",
    [
        ("Star batter who passed 17,000 runs in 312 innings", None),
        ("Record breaker", "too short"),
        ("One " * 19, "longer than"),
        ("Batter Virat Kohli, who broke a record", "contains the answer"),
        ("Record holder, first name Virat", "gives the name away"),
        ("Batter born in Delhi with a record", "Delhi is not in the text"),
        ("Star Indian batter who beat the record in Perth", None),
        ("Batter whose Kohl-like gaze won it", "too close"),
        ("Batter who cheered as Bumrah took five", "contains BUMRAH"),
        ("Batter who passed 18,000 runs", "18000 is not in the text"),
        ("Batter the article praises most", "talks about the article"),
        ("Batter with 5 letters in his name", "talks about"),
    ],
)
def test_clue_rules(clue, why):
    found = problem_with(clue, "KOHLI", ["KOHLI", "BUMRAH"], SPORTS)
    assert found is None if why is None else why in found


@pytest.mark.parametrize("clue", ["Delhi side that won a bidding war", "Side with Women in its name after a bidding war"])
def test_the_rest_of_a_name_is_a_giveaway_on_either_side(clue):
    story = article(3, "sports", "Delhi Capitals Women win", "The side won a bidding war.")
    assert "gives the name away" in problem_with(clue, "CAPITALS", ["CAPITALS"], story)


def test_an_ordinary_word_beside_the_answer_is_allowed():
    story = article(3, "entertainment", "Balaji Studio firing case", "Two men were held after shots at the studio of Balaji Studio.")
    assert problem_with("Studio where two men were held after shots", "BALAJI", ["BALAJI"], story) is None


def test_accents_cannot_hide_an_answer():
    assert problem_with("Forward Mbappé sits out the final", "MBAPPE", ["MBAPPE"], NEWS.articles[1])


@pytest.mark.parametrize(
    "raw, clean",
    [("batter with a record (5)", "Batter with a record"), ("“A record breaker.”", "A record breaker"), ("  Two   spaces. ", "Two spaces"), ("half\u2011size\u202fhike", "Half-size hike"), ("‘King’ of the chase, it’s said", "‘King’ of the chase, it’s said")],
)
def test_clues_are_tidied(raw, clean):
    assert tidy(raw) == clean


def sheet(**clues) -> dict:
    parts = lambda clue: dict(zip(("definition", "news"), clue.split(", ") if ", " in clue else (clue, "")))
    return {"clues": [{"answer": a, "first": parts(first), "second": parts(second)} for a, (first, second) in clues.items()]}


def test_a_clue_is_a_definition_joined_to_the_news():
    assert TwoParts(definition="rain shelter you carry.", news=" banned at Eden Gardens.").joined() == "Rain shelter you carry, banned at Eden Gardens"


GOOD_K, GOOD_B = "Star batter, holder of a new record in Perth", "Fast bowler, who took five in the win"


def test_the_spare_clue_is_used_when_the_first_breaks_a_rule():
    model = FakeModel(sheets=[sheet(KOHLI=("Kohli himself, in Perth", GOOD_K), BUMRAH=(GOOD_B, "x"))])
    assert ClueWriter(model).write([KOHLI, BUMRAH]) == ({"KOHLI": GOOD_K, "BUMRAH": GOOD_B}, {})
    assert len(model.prompts) == 1


def test_only_failed_words_are_asked_again_and_told_why():
    model = FakeModel(sheets=[sheet(KOHLI=("Kohli", "Kohli again"), BUMRAH=(GOOD_B, "x")), sheet(KOHLI=(GOOD_K, "x"))])
    clues, failed = ClueWriter(model).write([KOHLI, BUMRAH])
    assert clues["KOHLI"] == GOOD_K and not failed
    assert "were refused" in model.prompts[1] and "BUMRAH - HARD" not in model.prompts[1]


def test_a_word_with_no_working_clue_is_reported():
    bad = sheet(KOHLI=("Kohli", "Kohli"), BUMRAH=(GOOD_B, "x"))
    clues, failed = ClueWriter(FakeModel(sheets=[bad, sheet()])).write([KOHLI, BUMRAH])
    assert clues == {"BUMRAH": GOOD_B} and list(failed) == ["KOHLI"]


def test_lessons_change_the_prompt_and_no_lessons_leave_no_trace():
    plain = clue_messages([KOHLI], ["KOHLI"], [], {})
    assert plain == clue_messages([KOHLI], ["KOHLI"], (), {}) and "Lessons" not in plain[0]["content"]
    assert "- Name the team" in clue_messages([KOHLI], ["KOHLI"], ["Name the team"], {})[0]["content"]


def test_the_passage_keeps_the_sentences_about_the_answer():
    body = "It began early. " + "Nothing much happened here at all today. " * 40 + "Then Kohli hit the winning run. It ended."
    text = passage(article(1, "sports", "t", body), "KOHLI")
    assert text.startswith("It began early.") and "Kohli hit the winning run." in text and len(text.split()) <= 2 * PASSAGE_WORDS


# --- A whole puzzle ---

ANSWERS = {
    "sports": ["WICKET", "STRIKER", "BOWLER", "STADIUM", "COACH", "KEEPER", "TROPHY", "PENALTY"],
    "entertainment": ["TRAILER", "SINGER", "ALBUM", "ACTOR", "THEATRE", "DIRECTOR", "CONCERT", "SEQUEL"],
    "current_affairs": ["BUDGET", "SENATE", "TREATY", "MINISTER", "INFLATION", "TARIFF", "STARTUP", "ELECTION"],
}


@pytest.fixture
def day() -> tuple[DayNews, list[Candidate]]:
    articles, candidates = [], []
    for topic, answers in ANSWERS.items():
        for n, answer in enumerate(answers, start=1):
            articles.append(article(n, topic, f"News about number {n}", f"The {answer.lower()} was seen by many people."))
            candidates.append(Candidate(answer=answer, topic=topic, article_id=f"{topic}-{n:02}", evidence="x", in_headline=n % 2 == 0))
    return DayNews(news_date=DAY, articles=articles), candidates


def clue_every_word(prompt: str, skip: str = "") -> dict:
    asked = [line.split(" - ")[0] for line in prompt.splitlines() if line.endswith((" - EASY", " - HARD"))]
    return sheet(**{a: ("no", "no") if a == skip else ("Qqq zzz, qqq", "Zzz qqq, zzz") for a in asked})


def make_one(day, model, **changes):
    news, candidates = day
    return make.make_puzzle(news, candidates, PlayerModel(), model, **{"seed": 0, "puzzle_id": "dev-1", **changes})


@lru_cache  # the same words and seed always give the same grids, so the tests can share them
def _few_layouts(answers, seed, n):
    return build_layouts(list(answers), seed, n, max_starts=300)


@pytest.fixture(autouse=True)
def fewer_layouts(monkeypatch):
    from crossword.creator import optimise

    monkeypatch.setattr(optimise, "LAYOUTS_PER_PUZZLE", 20)
    monkeypatch.setattr(optimise, "build_layouts_parallel", lambda answers, seed, n: _few_layouts(tuple(answers), seed, n))


def test_a_finished_puzzle_passes_the_official_checker(day):
    puzzle, prediction = make_one(day, FakeModel(sheets=[clue_every_word]))
    assert check_errors(json.loads(json.dumps(puzzle.to_json_dict()))) == []
    assert {w.id: w.answer for w in puzzle.words} == {i: n.answer for i, n in prediction.words.items()}
    assert set(prediction.personas) == {p.name for p in PERSONAS} and {w.source.published_date for w in puzzle.words} == {DAY}


def test_a_puzzle_the_official_checker_refuses_is_never_returned(day, monkeypatch):
    monkeypatch.setattr(make, "stub_plays", lambda: stub_plays()[:2])
    with pytest.raises(PuzzleRejected):
        make_one(day, FakeModel(sheets=[clue_every_word]))


def test_a_word_without_a_clue_is_swapped_out(day):
    unwanted = make_one(day, FakeModel(sheets=[clue_every_word]))[0].words[0].answer
    model = FakeModel(sheets=[lambda p: clue_every_word(p, unwanted)] * 8)
    puzzle, prediction = make_one(day, model)
    assert unwanted not in {w.answer for w in puzzle.words} and unwanted in prediction.swapped_out


def test_it_gives_up_when_nothing_works(day):
    with pytest.raises(NoPuzzleError, match="working clue"):
        make_one(day, FakeModel(sheets=[sheet()] * 20))


def test_the_creator_never_plays_its_own_puzzle():
    """It may only learn from puzzles it has already published."""
    from pathlib import Path

    for path in Path(make.__file__).parent.glob("*.py"):
        assert "crossword.player" not in path.read_text(), path.name


@pytest.mark.parametrize("date", ["2026-12-22", "2026-12-28", "2027-01-02", "tomorrow"])
def test_create_refuses_days_that_are_not_for_development(date):
    result = CliRunner().invoke(app, ["create", "--date", date])
    assert result.exit_code == 1 and "not a development day" in result.output
