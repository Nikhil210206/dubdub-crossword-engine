"""Finds possible answers in one day's news. Learning never touches this step.

The model only names a story and a word. Code does the rest: it checks that the word is
really in the story, finds the sentence, and looks for the word in the day's headlines.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel
from wordfreq import zipf_frequency

from crossword.config import (
    ANSWERS_PER_TOPIC,
    CREATOR_READS_WORDS,
    MAX_ANSWER_LEN,
    MIN_ANSWER_LEN,
    PERSONAS,
    TOO_COMMON,
    ModelSpec,
)
from crossword.llm.client import LLMClient, Message, estimate_tokens
from crossword.models import Article, Candidate, Topic
from crossword.news.corpus import DayNews
from crossword.text import fold_accents

TOPIC_NAMES = {"sports": "sports", "entertainment": "entertainment", "current_affairs": "politics, business and technology"}

# Capitalised only because they start a sentence, so they are not part of a name.
LINK_WORDS = frozenset("the a an and but for in on at of by to with from as after before when while if his her its their this that".split())

# Filled in with .replace, because articles can contain curly brackets.
PROMPT = """Here are today's {{name}} stories from Indian news sites. Choose {{count}} answers from them for a news crossword.

A good answer:
- is ONE word of {{min}} to {{max}} letters, exactly as it is printed in its story, with no digits or hyphens. Never join two words: take KHER, not ANUPAMKHER
- is a noun, and makes sense by itself: not an adjective such as DIGITAL, and not half of a name, such as WARS from "Secret Wars" or NAGAR from "Ram Nagar"
- is what the story is about or a key part of it, so somebody who read the story would remember it
- is usually a surname, team, place, film or company, or a concrete noun such as TRAILER, WICKET or BUDGET

Avoid first names on their own, vague words such as REPORT, OFFICIAL or UPDATE, and words that are only mentioned in passing.

Choose a mix:
- {{shown}} answers that appear in their story's headline, and {{hidden}} that do NOT: a person, place, team or thing that matters in the text but is missing from the headline
- at least 4 that are ordinary nouns rather than names
- as many different stories as you can, at most 2 answers from one story
- short and long words

{{stories}}"""


class Pick(BaseModel):
    story: int
    answer: str


class Picks(BaseModel):
    answers: list[Pick]


@dataclass
class Found:
    candidates: list[Candidate] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)  # answer -> why it cannot be used


def fitting_messages(topic: Topic, articles: Sequence[Article], spec: ModelSpec) -> list[Message]:
    """Reads a little less of each story on the rare day whose stories would not fit in one call."""
    words = CREATOR_READS_WORDS
    messages = candidate_messages(topic, articles, words)
    while spec.tokens_per_minute and estimate_tokens(messages) + spec.max_output_tokens > spec.tokens_per_minute and words > 60:
        words -= 10
        messages = candidate_messages(topic, articles, words)
    return messages


def candidate_messages(topic: Topic, articles: Sequence[Article], words: int = CREATOR_READS_WORDS) -> list[Message]:
    stories = "\n\n".join(
        f"[{n}] {a.title}\n{' '.join(a.body.split()[:words])}" for n, a in enumerate(articles, start=1)
    )
    facts = {"name": TOPIC_NAMES[topic], "count": ANSWERS_PER_TOPIC, "shown": ANSWERS_PER_TOPIC // 2, "hidden": ANSWERS_PER_TOPIC - ANSWERS_PER_TOPIC // 2,
             "min": MIN_ANSWER_LEN, "max": MAX_ANSWER_LEN}
    prompt = PROMPT
    for name, value in facts.items():
        prompt = prompt.replace("{{" + name + "}}", str(value))
    return [{"role": "user", "content": prompt.replace("{{stories}}", stories)}]


def mentions(text: str, answer: str) -> int:
    """How often the answer appears as a whole word, ignoring capitals and accents."""
    return len(re.findall(rf"(?<![a-z0-9]){answer.lower()}(?![a-z0-9])", fold_accents(text).lower()))


def name_partners(answer: str, article: Article) -> set[str]:
    """Names next to the answer, in lower case: "virat" for KOHLI, "delhi" for CAPITALS.

    A word the article also prints without a capital, such as "studio", is ordinary and gives nothing away.
    """
    text = fold_accents(f"{article.title}. {article.body}")
    before = re.findall(rf"\b([A-Z][a-z]+) (?i:{answer})\b", text)
    after = re.findall(rf"\b(?i:{answer}) ([A-Z][a-z]+)", text)
    ordinary = LINK_WORDS | set(re.findall(r"\b[a-z]+\b", text))
    return {w.lower() for w in before + after} - ordinary


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def find_candidates(news: DayNews, client: LLMClient) -> Found:
    found = Found()
    for topic in (p.topic for p in PERSONAS):
        articles = [a for a in news.articles if a.topic == topic]
        for pick in client.ask(fitting_messages(topic, articles, client.spec), Picks).answers:
            answer = fold_accents(pick.answer).strip().upper()
            article = articles[pick.story - 1] if 1 <= pick.story <= len(articles) else None
            problem = _problem(answer, article, news.articles, found.candidates)
            if problem:
                found.dropped[answer] = problem
            else:
                found.candidates.append(_candidate(answer, article, news.articles))
    return found


def _candidate(answer: str, article: Article, all_articles: Sequence[Article]) -> Candidate:
    evidence = next((s for s in sentences(article.body) if mentions(s, answer)), article.title)
    return Candidate(
        answer=answer,
        topic=article.topic,
        article_id=article.id,
        evidence=evidence,
        in_headline=any(mentions(a.title, answer) for a in all_articles),  # every persona sees every headline
        part_of_name=bool(name_partners(answer, article)),
    )


def _problem(answer: str, article: Article | None, everything: Sequence[Article], chosen: Sequence[Candidate]) -> str | None:
    if not re.fullmatch(r"[A-Z]+", answer):
        return "not a single word of plain letters"
    if not MIN_ANSWER_LEN <= len(answer) <= MAX_ANSWER_LEN:
        return f"not {MIN_ANSWER_LEN} to {MAX_ANSWER_LEN} letters"
    if article is None:
        return "no such story"
    if not mentions(f"{article.title} {article.body}", answer):
        return "not in its story"
    if not mentions(article.title, answer) and mentions(article.body, answer) < 2:
        return "only mentioned in passing"  # too little to remember, or to write a true clue from
    if zipf_frequency(answer.lower(), "en") > TOO_COMMON:
        return "too common a word"
    if any(same_family(answer, c.answer) for c in chosen):
        return "too close to another answer"
    if any(_also_covers(a, answer) for a in everything if a.topic not in (article.topic, "other")):
        # Then another persona has read about it in full too, and its difficulty would be mislabelled.
        return "also a story in another topic"
    return None


def _also_covers(article: Article, answer: str) -> bool:
    """A passing mention is fine. A headline, or several mentions, means the story is about it."""
    return bool(mentions(article.title, answer)) or mentions(article.body, answer) >= 2


def same_family(one: str, other: str) -> bool:
    """ELECT and ELECTION, or INDIA and INDIAN: knowing one gives the other away."""
    one, other = one.lower(), other.lower()
    shared = next((i for i, (a, b) in enumerate(zip(one, other)) if a != b), min(len(one), len(other)))
    return shared >= max(4, 0.6 * min(len(one), len(other)))
