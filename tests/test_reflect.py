"""Policies, lessons and the reflection step. The model is replaced by canned replies."""

from __future__ import annotations

import pytest

from crossword.config import MAX_LESSON_WORDS, MAX_LESSONS, creator_spec
from crossword.creator.clues import PROMPT as CLUE_PROMPT
from crossword.creator.player_model import Counts, Observation, PlayerModel
from crossword.creator.policy import Lesson, Policy, diff, load_policy, save_policy, untrained_policy
from crossword.creator.reflect import (
    ReaderResult,
    Reflection,
    WordResult,
    lesson_problem,
    reflect,
    reflection_messages,
    solve_table,
)
from crossword.llm.client import InvalidOutputError, estimate_tokens

SOLVED = ReaderResult(expected=0.75, result="solved", guess="KOHLI")


def word(answer="KOHLI", level="easy", clue="India's former Test captain, back in Delhi colours", headline="Star returns to Ranji", **readers) -> WordResult:
    return WordResult(
        id="1A", answer=answer, topic="sports", level=level, in_headline=True, part_of_name=True, clue=clue, headline=headline,
        readers={"sports_fan": SOLVED, "entertainment_fan": SOLVED, "current_affairs_fan": SOLVED} | readers,
    )


WORDS = [
    word("RANJI", clue="Domestic cricket trophy, won by Vidarbha"),
    word(
        entertainment_fan=ReaderResult(expected=0.75, result="missed", guess="SHARMA", rejected=["ROHIT"]),
        current_affairs_fan=ReaderResult(expected=0.75, result="not reached"),
    ),
]
HISTORY = [{"easy, headline only": Counts(solved=2, missed=1)}]


def policy(*lessons: Lesson, round=1) -> Policy:
    return untrained_policy("groq/test", "abc").model_copy(update={"round": round, "lessons": list(lessons)})


def lesson(id="R1.1", text="Say which sport the person plays", applies_to="easy") -> Lesson:
    return Lesson(id=id, applies_to=applies_to, text=text, evidence="RANJI", changed_after_round=1)


class FakeReflector:
    spec = creator_spec()

    def __init__(self, *edits, fails=False):
        self.edits, self.fails, self.prompts = edits, fails, []

    def variant(self, **options):
        assert options == {"reasoning_effort": "medium"}
        return self

    def ask(self, messages, output):
        self.prompts.append(messages[0]["content"])
        if self.fails:
            raise InvalidOutputError("no usable answer")
        assert output is Reflection
        return Reflection.model_validate({"what_happened": "Easy clues were too vague.", "edits": list(self.edits)})


def edit(action="add", lesson="", applies_to="easy", text="Name the job the person is best known for", evidence="KOHLI") -> dict:
    return {"action": action, "lesson": lesson, "applies_to": applies_to, "text": text, "evidence": evidence}


def run(before: Policy, *edits, **options):
    return reflect(before, 2, WORDS, HISTORY, FakeReflector(*edits, **options))


# --- Policies ---


def test_the_untrained_policy_knows_nothing():
    start = untrained_policy("groq/test", "abc")
    assert start.round == 0 and start.player_model == PlayerModel() and start.lessons == [] and start.lesson_lines() == []
    assert set(start.prompt_hashes) == {"answers", "clues", "reflection"}


def test_a_policy_survives_saving(tmp_path):
    before = policy(lesson())
    before = before.model_copy(update={"player_model": PlayerModel().updated([Observation(persona="sports_fan", bucket="full/easy", solved=True)])})
    path = save_policy(before, tmp_path)
    assert path.name == "policy_round_1.json" and load_policy(path) == before


def test_lessons_say_which_clues_they_are_for():
    assert policy(lesson(), lesson("R1.2", "Keep it short", "both")).lesson_lines() == [
        "EASY clues: Say which sport the person plays",
        "All clues: Keep it short",
    ]


def test_the_diff_lists_every_change_and_nothing_else():
    old = policy(lesson("R1.1"), lesson("R1.2", "Use the product name"), lesson("R1.3", "Keep this one"))
    model = old.player_model.updated([Observation(persona="sports_fan", bucket="full/easy", solved=False)] * 4)
    new = old.model_copy(
        update={"player_model": model, "lessons": [lesson("R1.1", "Say which team"), lesson("R1.3", "Keep this one"), lesson("R2.1", "A new one")]}
    )
    change = diff(old, new)
    assert [x.id for x in change.added] == ["R2.1"] and [x.id for x in change.removed] == ["R1.2"]
    assert [(x.id, x.before, x.after) for x in change.changed] == [
        ("R1.1", "EASY clues: Say which sport the person plays", "EASY clues: Say which team")
    ]
    assert {r.bucket for r in change.rates} == {"full/easy"}
    own = next(r for r in change.rates if r.persona == "sports_fan")
    assert own.before == pytest.approx(0.85) and own.after < own.before
    assert diff(old, old).rates == [] and not diff(old, old).lessons_changed


# --- What the model is shown ---


def test_the_biggest_surprises_come_first_with_every_guess():
    prompt = reflection_messages(policy(lesson()), 2, WORDS, HISTORY)[0]["content"]
    assert prompt.index("KOHLI") < prompt.index("RANJI")
    assert "expected 75%, MISSED with SHARMA" in prompt and "ROHIT did not fit" in prompt and "not reached" in prompt
    assert "R1.1" in prompt and "Say which sport the person plays" in prompt
    assert "KOHLI (part of a longer name)" in prompt
    assert "{{" not in prompt


def test_reflection_is_told_that_code_controls_the_difficulty():
    prompt = reflection_messages(policy(), 1, WORDS, HISTORY)[0]["content"]
    assert "Code decides how many clues are EASY and how many are HARD" in prompt and "None yet" in prompt


def test_the_longest_reflection_fits_the_per_minute_limit():
    full = policy(*[lesson(f"R1.{n}", "word " * MAX_LESSON_WORDS) for n in range(MAX_LESSONS)])
    wrong = ReaderResult(expected=0.75, result="missed", guess="ABCDEFGHI", rejected=["ABCDEFGHI", "ABCDEFGHI"])
    busy = [word("ABCDEFGHI", clue="seventeen " * 18, headline="longheadline " * 25, sports_fan=wrong, entertainment_fan=wrong, current_affairs_fan=wrong)] * 8
    rounds = [solve_table([Observation(persona="sports_fan", bucket=b, solved=True) for b in ("full/easy", "full/hard", "headline/easy/shown", "headline/hard/hidden")])] * 5
    spec = creator_spec()
    assert estimate_tokens(reflection_messages(full, 5, busy, rounds)) + spec.max_output_tokens <= spec.tokens_per_minute


def test_the_solve_table_groups_by_level_and_by_how_much_was_read():
    seen = [("full/easy", True), ("headline/easy/shown", True), ("headline/easy/hidden", False), ("headline/hard/hidden", False)]
    table = solve_table([Observation(persona="sports_fan", bucket=b, solved=s) for b, s in seen])
    assert table["easy, read the story"] == Counts(solved=1) and table["easy, headline only"] == Counts(solved=1, missed=1)
    assert table["hard, headline only"] == Counts(missed=1) and "hard, read the story" not in table


# --- What its edits do ---


def test_lessons_are_added_changed_and_removed():
    before = policy(lesson("R1.1"), lesson("R1.2", "Use the product name"))
    after = run(before, edit("change", "R1.1", text="Say which team the person plays for"), edit("remove", "R1.2"))
    assert [(x.id, x.text, x.changed_after_round) for x in after.lessons] == [("R1.1", "Say which team the person plays for", 2)]
    added = run(before, edit())
    assert added.lessons[-1].id == "R2.1" and added.what_happened == "Easy clues were too vague." and not added.refused
    assert len(before.lessons) == 2  # the old policy is left alone


def test_no_edits_keep_the_lessons():
    assert run(policy(lesson())).lessons == [lesson()]


def test_only_two_edits_count():
    after = run(policy(), edit(text="First lesson about jobs"), edit(text="Second lesson about teams"), edit(text="Third lesson about films"))
    assert len(after.lessons) == 2 and "at most 2" in after.refused[0]


def test_a_seventh_lesson_is_refused():
    full = policy(*[lesson(f"R1.{n}", f"Lesson number {n} here") for n in range(MAX_LESSONS)])
    after = run(full, edit())
    assert len(after.lessons) == MAX_LESSONS and "already 6 lessons" in after.refused[0]


@pytest.mark.parametrize(
    "bad, why",
    [
        (edit(text="Mention Kohli by his team"), "names something from this puzzle"),
        (edit(text="Always bring up Vidarbha when you can"), "names something from this puzzle"),
        (edit(text="Say how many letters the answer has"), "letters"),
        (edit(text="Give its first letter as a hint"), "letters"),
        (edit(text="word " * (MAX_LESSON_WORDS + 1)), "longer than"),
        (edit(text="Be clear"), "too short"),
        (edit(text="EASY clues: say which sport the person plays."), "already a lesson"),
        (edit(lesson="R1.1", text="Say which sport the person plays"), "already a lesson"),
        (edit("change", "R9.9"), "no lesson R9.9"),
        (edit("remove", "R9.9"), "no lesson R9.9"),
    ],
)
def test_bad_edits_are_refused_with_a_reason_and_change_nothing(bad, why):
    after = run(policy(lesson()), bad)
    assert after.lessons == [lesson()] and why in after.refused[0]


def test_a_lesson_needs_clues_of_its_level_in_the_round():
    after = run(policy(lesson("R1.1", applies_to="hard")), edit(applies_to="hard"), edit("remove", "R1.1"))
    assert after.lessons == [] and "no hard clues this round" in after.refused[0]
    assert len(run(policy(), edit(applies_to="both")).lessons) == 1


def test_ordinary_lessons_are_allowed():
    for text in ("Name the sport and the team for a surname", "Say whether the answer is a first name or a surname", "Use the everyday meaning first"):
        assert lesson_problem(text, WORDS, []) is None


def test_a_lesson_keeps_one_level_label():
    assert run(policy(), edit(text="EASY clues: say what the company sells.")).lessons[0].line() == "EASY clues: Say what the company sells"


def test_a_failed_reflection_keeps_the_lessons():
    after = run(policy(lesson()), fails=True)
    assert after.lessons == [lesson()] and "no usable answer" in after.refused[0] and after.what_happened == ""


def test_the_clue_prompt_still_fits_with_every_lesson_and_every_word_refused():
    """Longest possible clue request: too big, and an unattended run would stop."""
    from test_creator import article

    from crossword.creator.clues import PASSAGE_WORDS, Job, clue_messages
    from crossword.models import Candidate

    sentence = "Seventeen wickets tumbled around Abcdefghi yesterday evening. "
    story = article(1, "sports", "headline " * 20, sentence * (2 * PASSAGE_WORDS))
    jobs = [Job(Candidate(answer=f"ABCDEFGH{x}", topic="sports", article_id="a", evidence="x", in_headline=True), "easy", story) for x in "IJKLMNOP"]
    refused = {j.word.answer: '"Abcdefghij" is printed right next to the answer, so it gives the name away' for j in jobs}
    lessons = ["EASY clues: " + "seventeen " * MAX_LESSON_WORDS] * MAX_LESSONS
    spec = creator_spec()
    size = estimate_tokens(clue_messages(jobs, [j.word.answer for j in jobs], lessons, refused))
    assert size + spec.max_output_tokens <= spec.tokens_per_minute, size
    assert "{{lessons}}" in CLUE_PROMPT


def test_words_nobody_reached_are_not_surprises():
    unreached = ReaderResult(expected=0.9, result="not reached")
    quiet = word(sports_fan=unreached, entertainment_fan=unreached, current_affairs_fan=unreached)
    assert quiet.surprise == 0 and word().surprise == pytest.approx(0.75)
