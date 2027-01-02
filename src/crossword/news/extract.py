"""Turns a web page into a clean story: title, publication time, sections and text."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from urllib.parse import urlsplit

from crossword.config import MIN_ARTICLE_WORDS
from crossword.news.commoncrawl import Page
from crossword.news.outlets import outlet_for

STORY_TYPES = {"article", "newsarticle", "reportagenewsarticle", "analysisnewsarticle", "reviewnewsarticle", "blogposting"}
SKIPPED_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "figure", "button", "select"}
ENGLISH = {"the", "of", "to", "and", "in", "a", "is", "for", "on", "that", "was", "with", "has", "as", "at", "by", "from"}
# Sentences that sites add around a story. They are not news, and would end up in clues.
SITE_LINES = re.compile(
    r"(?i)^\W*(also read|read also|read more|must read|also see|click here|follow us|subscribe|download the|join (us|our)|"
    r"watch( the| this| full)? (video|live|here|now)|disclaimer|advertisement|(photo|image) credit|catch all|get the latest|"
    r"stay (tuned|updated)|sign up|log ?in|copyright|©|more stories like this|with (agency )?inputs|first published|published (on|by)|"
    r"(this|the) (story|report|article|content|copy) (has been|is|was|has not been) "
    r"(auto|published|edited|syndicated|generated|sponsored|produced|originally|taken|sourced))"
)
SITE_MENUS = re.compile(r"(?i)\|.*\||stay updated with (the )?latest|\bt\.co/|pic\.twitter\.com")  # menus and embedded tweets
INLINE_LINKS = re.compile(r"(?i)\b(also read|read also|read more|also see)\s*[:|–-][^.\n]*[.\n]?|\s*-\s*Ends\s*(Must Watch)?\s*$")


@dataclass(frozen=True)
class Story:
    url: str
    outlet: str
    title: str
    published: datetime  # always has a time zone
    sections: tuple[str, ...]
    sentences: tuple[str, ...]


def extract(page: Page) -> Story | None:
    """None if the page is not a free, dated, English news story with enough text."""
    facts = _story_facts(page.html)
    if facts is None or facts.get("isAccessibleForFree") in (False, "False", "false"):
        return None
    published = _when(facts.get("datePublished") or _meta(page.html, "article:published_time"))
    title = _without_site_name(_clean(facts.get("headline") or _meta(page.html, "og:title") or ""))
    sentences = _sentences(facts.get("articleBody"), page.html)
    if not published or not title or _words(sentences) < MIN_ARTICLE_WORDS or not _is_english(title, sentences):
        return None
    section = facts.get("articleSection") or _meta(page.html, "article:section") or ()
    sections = tuple(str(s) for s in ([section] if isinstance(section, str) else section))
    return Story(page.url, outlet_for(page.url) or "", title, published, sections, sentences)


def _story_facts(text: str) -> dict | None:
    """The page's own machine-readable description of its story. None for live blogs, which change all day."""
    found: dict = {}
    for item in _json_ld(text):
        kinds = item.get("@type")
        kinds = {str(k).lower() for k in (kinds if isinstance(kinds, list) else [kinds])}
        if "liveblogposting" in kinds:
            return None
        if kinds & STORY_TYPES:
            for key, value in item.items():
                if value not in (None, "", []):
                    found.setdefault(key, value)
    return found


def _json_ld(text: str) -> Iterator[dict]:
    for match in re.finditer(r"(?is)<script[^>]+application/ld\+json[^>]*>(.*?)</script>", text):
        try:
            waiting = [json.loads(match[1], strict=False)]
        except ValueError:
            continue
        while waiting:
            item = waiting.pop(0)
            if isinstance(item, list):
                waiting = item + waiting
            elif isinstance(item, dict):
                yield item
                waiting += [item["@graph"]] if isinstance(item.get("@graph"), list) else []


def _meta(text: str, name: str) -> str | None:
    for tag in re.findall(r"(?i)<meta\s[^>]*>", text):
        fields = {k.lower(): a or b for k, a, b in re.findall(r"""([\w:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""", tag)}
        if name in (fields.get("property"), fields.get("name")):
            return fields.get("content")
    return None


def _when(value: object) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(value).strip())
    except ValueError:
        return None
    return moment if moment.tzinfo else None  # without a time zone we cannot tell the day


def _clean(text: str) -> str:
    # Some sites escape twice, so "&amp;#8217;" needs two passes.
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(str(text))))).strip()


def _without_site_name(title: str) -> str:
    """ "Fog hits flights | Latest News Delhi" and "Exclusive | Fog hits flights" both become "Fog hits flights"."""
    return max(re.split(r"\s\|\s", title), key=len).strip()


def _sentences(body: object, text: str) -> tuple[str, ...]:
    """The text the site labels as the story. Its <p> paragraphs only if that is missing or has lost its punctuation.

    A short but proper label means a short story. Its page is mostly links to other stories, so
    using the paragraphs would mix their facts into this one.
    """
    labelled = _tidy([html.unescape(body)]) if isinstance(body, str) else ()
    if _words(labelled) >= 15 and _words(labelled) <= 60 * len(labelled):
        return labelled
    reader = _ParagraphReader()
    try:
        reader.feed(text)
    except AssertionError:  # Python's parser gives up on some broken markup; keep what it read so far
        pass
    return _tidy(p for p in reader.paragraphs if len(p.split()) >= 8)


def _tidy(parts) -> tuple[str, ...]:
    sentences: list[str] = []
    for part in parts:
        part = re.sub(r"(?i)</p>|<br\s*/?>", "\n", part)
        for line in part.split("\n"):
            # Some sites glue sentences together: "the funds.Banks said".
            line = re.sub(r"(?<=[a-z0-9)][.!?])(?=[A-Z“])|(?<=[.!?][”\"’'])(?=[A-Z“])", " ", _clean(INLINE_LINKS.sub(" ", line)))
            sentences += re.split(r"(?<=[.!?])\s+(?=[A-Z“\"‘'])", line)
    return tuple(dict.fromkeys(s for s in sentences if s and not SITE_LINES.match(s) and not SITE_MENUS.search(s)))


class _ParagraphReader(HTMLParser):
    """Collects the text of every <p> that is not inside a menu, caption, form or script."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.paragraphs: list[str] = []
        self._skipping: list[str] = []
        self._open: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag in SKIPPED_TAGS:
            self._skipping.append(tag)
        elif tag == "p":
            self._finish()
            self._open = []

    def handle_endtag(self, tag):
        if tag in self._skipping:
            while self._skipping.pop() != tag:
                pass
        elif tag in ("p", "article", "body"):
            self._finish()

    def handle_data(self, data):
        if self._open is not None and not self._skipping:
            self._open.append(data)

    def _finish(self):
        if self._open:
            self.paragraphs.append("".join(self._open))
        self._open = None


def _words(sentences) -> int:
    return sum(len(s.split()) for s in sentences)


def _is_english(title: str, sentences: tuple[str, ...]) -> bool:
    """Judged from the words themselves, because sites often mislabel the language."""
    words = re.findall(r"\w+", " ".join(sentences).lower())
    latin = sum(ch.isascii() for ch in title) / len(title)
    return latin > 0.8 and sum(w in ENGLISH for w in words) / max(len(words), 1) > 0.15


def section_names(story: Story) -> list[str]:
    """Names such as "cricket" or "politics-and-nation" from the address. Longer parts are the headline, so they don't count."""
    parts = [p for p in urlsplit(story.url).path.lower().split("/") if p and not re.search(r"\d{3,}|\.", p)]
    return [p for p in parts if len(p.split("-")) <= 3] + [s.lower() for s in story.sections]
