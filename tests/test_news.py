"""Cleaning pages, sorting them into topics and picking a day's articles. No network."""

from __future__ import annotations

import json
from datetime import date, datetime

import pytest
from typer.testing import CliRunner

from crossword.cli import app
from crossword.config import MAX_ARTICLE_WORDS, TOPICS
from crossword.news import corpus, fetch
from crossword.news.commoncrawl import NewsError, Page, Slice
from crossword.news.corpus import day_path, load_day
from crossword.news.extract import Story, extract
from crossword.news.select import MAX_PER_OUTLET, WANTED, choose_articles, missing, usable_stories
from crossword.news.outlets import OUTLETS
from crossword.news.topics import OUTLET_TOPICS, topic_of

DAY = date(2026, 12, 18)
NOON = "2026-12-18T12:00:00+05:30"


def prose(seed: str, words: int = 200) -> str:
    """English-looking sentences that differ for every seed."""
    return " ".join(f"The {seed} report number {i} was sent to the court in Delhi." for i in range(words // 12 + 1))


def page(url="https://www.livemint.com/sports/cricket-news/a-b-c-d-1.html", body=None, extra="", **facts) -> Page:
    facts = {"@type": "NewsArticle", "headline": "India win in Perth", "datePublished": NOON, "articleBody": body or prose("x")} | facts
    facts = {k: v for k, v in facts.items() if v is not None}
    return Page(url, f'<html><script type="application/ld+json">{json.dumps(facts)}</script>{extra}</html>')


def story(title: str, url="https://www.livemint.com/politics/a-b-c-d-1.html", outlet="Mint", when=NOON, lines=(), sections=()) -> Story:
    return Story(url, outlet, title, datetime.fromisoformat(when), tuple(sections), (prose(title), *lines))


# --- Cleaning a page ---


def test_a_normal_story_is_read_from_the_pages_own_description():
    found = extract(page())
    assert (found.title, found.outlet, found.published.isoformat()) == ("India win in Perth", "Mint", NOON)


@pytest.mark.parametrize(
    "why, bad",
    [
        ("paywalled", page(isAccessibleForFree=False)),
        ("no date", page(datePublished=None)),
        ("no time zone, so the day is unknown", page(datePublished="2026-12-18T12:00:00")),
        ("too short", page(body="The court said no.")),
        ("Spanish", page(body="El equipo de la ciudad gana el partido con un gol en los minutos finales. " * 20)),
        ("Hindi", page(headline="भारत ने पर्थ में जीत दर्ज की", body="भारत ने पर्थ में जीत दर्ज की। " * 60)),
        ("live blog", page(**{"@type": "LiveBlogPosting"})),
        ("story page that is also a live blog", page(**{"@type": ["NewsArticle", "LiveBlogPosting"]})),
        ("Hindi headline over English text", page(headline="भारत ने पर्थ में जीत दर्ज की")),
    ],
)
def test_pages_we_cannot_use_are_dropped(why, bad):
    assert extract(bad) is None, why


def test_headline_loses_the_site_name_and_double_escaping():
    assert extract(page(headline="Fog hits Delhi flights | Latest News Delhi")).title == "Fog hits Delhi flights"
    assert extract(page(headline="Exclusive | Fog hits Delhi flights")).title == "Fog hits Delhi flights"
    assert extract(page(headline="Khan&amp;#8217;s film opens")).title == "Khan’s film opens"


def test_paragraphs_are_used_when_the_description_has_no_text_and_menus_are_not():
    html = f"<nav><p>{'menu words here ' * 5}</p></nav><article><p>{prose('real')}</p><script>var p = '<p>code</p>'</script></article>"
    text = " ".join(extract(page(body=" ", extra=html)).sentences)
    assert "real report" in text and "menu" not in text and "code" not in text


def test_paragraphs_are_used_when_the_description_lost_its_punctuation():
    broken = "the court in Delhi said that the film was good and " * 20
    assert extract(page(body=broken, extra=f"<p>{prose('whole')}</p>")).sentences[0].startswith("The whole report")


def test_a_short_story_is_not_padded_with_text_from_the_rest_of_the_page():
    short = "The court in Delhi said no to the plea. The next hearing is on Monday, a lawyer said after the order."
    assert extract(page(body=short, extra=f"<p>{prose('unrelated')}</p>")) is None


def test_broken_markup_does_not_stop_the_run():
    assert extract(page(body=" ", extra=f"<p>{prose('kept')}</p><p>next</p><![foo[ broken ]]>")).sentences


def test_glued_sentences_are_separated_and_site_lines_removed():
    body = prose("x") + "The tap was shut.Banks said so (on Friday).Disclaimer: made by a machine. Also Read: Gold hits record. Download the TOI App. Delhi AQI | Weather | Petrol"
    text = " ".join(extract(page(body=body)).sentences)
    assert "shut. Banks said so (on Friday)." in text
    assert not any(bad in text for bad in ("Gold hits", "TOI App", "AQI", "machine"))


def test_tweets_and_end_tags_are_removed():
    body = prose("x") + " Toss update from the ground https://t.co/abc123. He won in the end.- EndsMust Watch"
    sentences = extract(page(body=body)).sentences
    assert sentences[-1] == "He won in the end." and not any("t.co" in s for s in sentences)


def test_a_real_sentence_about_a_report_is_kept():
    line = "The report was released by the auditor on Friday."
    assert line in extract(page(body=prose("x") + " " + line)).sentences


# --- Topics ---


@pytest.mark.parametrize(
    "url, outlet, topic",
    [
        ("https://economictimes.indiatimes.com/world/sports/can-he-come-back-and-play/articleshow/1.cms", "The Economic Times", "sports"),
        ("https://economictimes.indiatimes.com/industry/media/entertainment/new-rules-for-all-apps/articleshow/3.cms", "The Economic Times", "current_affairs"),
        ("https://www.india.com/news/transport-strike-hits-all-of-mumbai-today", "India.com", "other"),
        ("https://timesofindia.indiatimes.com/entertainment/hindi/music/a-song-for-the-ages/articleshow/2.cms", "The Times of India", "entertainment"),
        ("https://www.hindustantimes.com/india-news/sports-minister-of-india-resigns-101.html", "Hindustan Times", "current_affairs"),
        ("https://www.hindustantimes.com/cities/delhi-news/film-city-plan-gets-new-site-101.html", "Hindustan Times", "other"),
        ("https://www.goal.com/en/news/arsenal-win/blt123", "Goal", "sports"),
        ("https://www.india.com/astrology/a-lucky-day-for-all-signs", "India.com", None),
        ("https://www.business-standard.com/content/specials/health-checks-to-consider-1.html", "Business Standard", None),
    ],
)
def test_topic_comes_from_the_section_not_the_headline(url, outlet, topic):
    assert topic_of(story("A plain headline", url, outlet)) == topic


def test_the_outlets_own_section_label_is_used_when_the_address_has_none():
    assert topic_of(story("A plain headline", "https://www.news18.com/x-1.html", "News18", sections=["Tech & Internet"])) == "current_affairs"


@pytest.mark.parametrize(
    "title",
    ["Wordle hints for today", "Arsenal tickets: prices and how to buy", "Gold rate today in Delhi", "India vs NZ live score", "49ers vs Chargers picks & odds", "Chennai weather update: rain likely"],
)
def test_pages_that_are_not_news_are_dropped(title):
    assert topic_of(story(title)) is None


# --- Picking a day's articles ---


def test_only_stories_from_that_day_in_india_count():
    early = story("Alpha alone", when="2026-12-17T18:30:00+00:00")  # exactly midnight in India
    late = story("Bravo apart", when="2026-12-18T18:29:59+00:00")
    before = story("Charlie before", when="2026-12-17T18:29:59+00:00")
    after = story("Delta after", when="2026-12-18T18:30:00+00:00")
    assert {s.title for s in usable_stories(DAY, [early, late, before, after])["current_affairs"]} == {"Alpha alone", "Bravo apart"}


def test_the_same_story_twice_counts_once():
    again = story("Kohli hits a century in Perth Test", "https://www.hindustantimes.com/cricket/x-y-z-w.html", "Hindustan Times")
    found = usable_stories(DAY, [story("Kohli hits century in Perth Test"), again, story("Budget date announced")])
    assert sum(map(len, found.values())) == 2


def test_of_two_copies_the_earliest_is_kept_whatever_order_they_arrive_in():
    first = story("Kohli hits a century in Perth", outlet="IANS", when="2026-12-18T09:00:00+05:30")
    second = story("Kohli hits a century in Perth", outlet="Mint", when=NOON)
    for arrival in ([first, second], [second, first]):
        assert [s.outlet for s in usable_stories(DAY, arrival)["current_affairs"]] == ["IANS"]


def test_sentences_repeated_across_an_outlets_stories_are_removed():
    advert = "Our app brings you the best of the news."
    found = usable_stories(DAY, [story("Alpha alone", lines=[advert]), story("Bravo apart", lines=[advert])])["current_affairs"]
    assert len(found) == 2 and not any(advert in s.sentences for s in found)


def many(topic_url: str, outlet: str, count: int) -> list[Story]:
    return [story(f"{outlet}{i} item{outlet}{i} only{outlet}{i}", f"https://{outlet}.com/{topic_url}/{i}", outlet) for i in range(count)]


def test_no_outlet_fills_a_topic_unless_the_limit_is_lifted():
    stories = many("politics", "Mint", 30) + many("politics", "IANS", 3)
    limited = [a for a in choose_articles(DAY, stories)]
    assert [a.source for a in limited].count("Mint") == MAX_PER_OUTLET and len(limited) == MAX_PER_OUTLET + 3
    assert missing(limited)["current_affairs"] == WANTED["current_affairs"] - len(limited)
    assert "current_affairs" not in missing(choose_articles(DAY, stories, None))


def test_the_pick_does_not_depend_on_the_order_stories_arrive():
    stories = many("politics", "Mint", 20) + many("politics", "IANS", 20)
    assert choose_articles(DAY, stories) == choose_articles(DAY, stories[::-1])


def test_articles_are_cut_to_what_the_player_reads():
    (article,) = choose_articles(DAY, [story("Alpha alone", lines=[prose("long", 2000)])])
    assert len(article.body.split()) == MAX_ARTICLE_WORDS and article.published_date == "2026-12-18"


# --- The fetch command ---


@pytest.mark.parametrize(
    "text, days",
    [("2026-12-18", [18]), ("2026-12-18..2026-12-20", [18, 19, 20]), ("2026-12-20,2026-12-18..2026-12-19,2026-12-18", [18, 19, 20])],
)
def test_dates(text, days):
    assert [d.day for d in fetch.parse_dates(text)] == days


@pytest.mark.parametrize("text", ["18 Dec", "", "2026-12-20..2026-12-18", "2026-12-18..x"])
def test_bad_dates_are_explained(text):
    with pytest.raises(NewsError):
        fetch.parse_dates(text)


SECTIONS = {"sports": "cricket", "entertainment": "movies", "current_affairs": "politics", "other": "health"}


@pytest.fixture
def archive(monkeypatch, tmp_path):
    """Two files. Each slice holds two stories per topic, from a different outlet in each file."""
    hosts = {"a": "www.livemint.com", "b": "www.news18.com"}
    reads: list[tuple[str, int]] = []

    def read_slice(path, offset, length, http, cache):
        reads.append((path, offset))
        pages = [
            page(f"https://{hosts[path]}/{SECTIONS[t]}/p-{offset}-{i}", prose(f"{path}{t}{offset}{i}"), headline=f"{path}{t} {offset}one{i} {offset}two{i}")
            for t in TOPICS
            for i in range(2)
        ]
        return Slice(pages, offset + 1, False)

    monkeypatch.setattr(fetch, "read_slice", read_slice)
    monkeypatch.setattr(fetch, "listing_for", lambda day, http: [])
    monkeypatch.setattr(fetch, "files_for", lambda day, listing: ["a", "b"])
    monkeypatch.setattr(corpus, "NEWS_DIR", tmp_path)
    return reads


def run_fetch(*args):
    return CliRunner().invoke(app, ["fetch", "--dates", "2026-12-18", *args])


def test_fetch_reads_on_until_every_topic_has_enough(archive):
    result = run_fetch()
    news = load_day(day_path(DAY))
    assert result.exit_code == 0, result.output
    assert not missing(news.articles) and max(offset for _, offset in archive) < fetch.MAX_ROUNDS
    assert "one0" not in result.output  # no headline is ever shown


def test_a_saved_day_is_not_fetched_again_unless_forced(archive):
    run_fetch()
    before, saved = len(archive), day_path(DAY).read_bytes()
    assert "already saved" in run_fetch().output and len(archive) == before
    run_fetch("--force")
    assert len(archive) == 2 * before and day_path(DAY).read_bytes() == saved


def test_a_day_without_enough_news_fails_and_saves_nothing(archive, monkeypatch):
    monkeypatch.setattr(fetch, "read_slice", lambda path, offset, *_: Slice([page()], offset + 1, False))
    result = run_fetch()
    assert result.exit_code == 1 and "more entertainment" in result.output
    assert not day_path(DAY).exists()


def test_a_file_is_never_read_past_its_end(archive, monkeypatch):
    usual, reads = fetch.read_slice, []

    def short_first_file(path, offset, *rest):
        reads.append((path, offset))
        part = usual(path, offset, *rest)
        return Slice(part.pages, part.next_offset, at_end=path == "a")

    monkeypatch.setattr(fetch, "read_slice", short_first_file)
    assert run_fetch().exit_code == 0
    assert [offset for path, offset in reads if path == "a"] == [0] and ("b", 1) in reads


def test_fetch_stops_when_every_file_is_finished(archive, monkeypatch):
    monkeypatch.setattr(fetch, "read_slice", lambda path, offset, *_: Slice([page()], offset + 1, at_end=True))
    result = run_fetch()
    assert result.exit_code == 1 and "read part 1" in result.output and "read part 2" not in result.output


def test_fetch_explains_a_bad_date():
    result = CliRunner().invoke(app, ["fetch", "--dates", "tomorrow"])
    assert result.exit_code == 2 and "not a date" in result.output




def test_every_single_topic_outlet_is_on_the_list():
    assert set(OUTLET_TOPICS) <= set(OUTLETS.values())
