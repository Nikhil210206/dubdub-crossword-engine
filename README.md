# dubdub Crossword Engine

Two AI agents and a feedback loop:

- **The creator** turns one day's news into a 9×9 crossword with 8 connected words. It learns from how each puzzle is played.
- **The player** solves every puzzle as three different news readers. It is frozen: it never learns, never changes and never sees the answers.

The goal is a puzzle that is neither too easy nor too hard: **every reader solves 5 or 6 of the 8 words.**

| Reader | Reads in full | Everything else | Gives up after |
|---|---|---|---|
| `sports_fan` | Sports | Headlines only | 3 misses in a row |
| `entertainment_fan` | Entertainment | Headlines only | 4 misses in a row |
| `current_affairs_fan` | Politics, business, technology | Headlines only | 6 misses in a row |

## Status

| Part | State |
|---|---|
| Setup, LLM client, official checker as a hard gate | Built |
| Grid builder and numbering | Built |
| Frozen player and `play` command | Built |
| Player model, exact simulator, puzzle optimiser | Built |
| News fetching (`fetch`) | Built |
| Finding answers and writing clues (`create`) | Built, and tried on development days |
| Training loop, lessons and improvement log (`train`) | Built |
| `baseline`, `evaluate`, `final`, `report` | Built |
| Official training run and final puzzles | Next |

There are no official training results yet.

## Quick start

You need Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
uv sync --extra dev          # exact versions from uv.lock
ollama pull qwen3:8b         # the player runs on your own machine (about 5 GB)
```

Watch the player solve the official sample puzzle. This needs Ollama running, but no keys. The news for it is made up.

```bash
uv run python -m crossword play --puzzle starter/sample_puzzle.json --news tests/fixtures/sample_news.json --verbose
```

Download a day of real news. This needs no key and no account, only internet:

```bash
uv run python -m crossword fetch --dates 2026-12-18
```

Run the tests. These need no keys, no Ollama and no internet.

```bash
uv run pytest -q
```

### Keys

Only puzzle writing needs a key. Copy the example file, fill it in, then check everything:

```bash
cp .env.example .env
uv run python -m crossword doctor
```

| Variable | For |
|---|---|
| `GROQ_API_KEY` | The creator's model. Free from [console.groq.com/keys](https://console.groq.com/keys), no card needed |
| `CEREBRAS_API_KEY` | Optional: the same model with higher limits. Set `CREATOR_PROVIDER=cerebras` to use it |

`doctor` never prints a key, and `.env` is never committed.

## Commands

| Command | What it does |
|---|---|
| `doctor` | Checks the key, the models, the news archive and the starter files |
| `fetch --dates DAYS` | Downloads and cleans the news. Takes `2026-12-18..2026-12-21` or days separated by commas |
| `create --date DAY` | Makes one puzzle with the untrained creator. Development days only |
| `train` | Runs all 5 training rounds in one go and writes `improvement_log.md` |
| `baseline` | Plays the 5 training days again with a creator that never learns |
| `evaluate` | Compares the trained and untrained creators on the 3 held-out days |
| `final` | Makes and plays the 3 puzzles to submit, in `outputs/final/` |
| `report` | Shows whether learning helped, in `outputs/report.md` |
| `play --puzzle FILE` | Plays a puzzle and runs the official checker on the result |

`fetch` shows counts only, never headlines, so nobody can tune anything on the final days. It downloads roughly 0.4 to 1.2 GB for each day, keeps only the articles, and carries on where it stopped if interrupted.

To repeat the whole experiment, run these in order. Only `report` works without a key:

```bash
uv run python -m crossword fetch --dates 2026-12-22..2026-12-24,2026-12-26..2027-01-02
uv run python -m crossword train
uv run python -m crossword final
uv run python -m crossword evaluate
uv run python -m crossword baseline
uv run python -m crossword report
```

- Nobody has to step in between rounds. If a run is stopped, the same command repeats the finished part from saved replies and carries on.
- `train` will not replace a finished run unless you add `--again`.
- `train`, `evaluate`, `final` and `baseline` also take `--dates` with development days, for practice. Practice results go to `runs/dev/`, never to the official folders.
- On Groq's free tier, expect to wait for the daily limit: training uses about 100,000 of its 200,000 tokens.

Useful `play` options:

- `--persona sports_fan` plays as one reader. The default is all three.
- `--verbose` shows every move and the grid filling in.
- `--live` asks the model again instead of using saved replies.
- `--out FILE` saves the puzzle with its plays. It needs all three readers.

To check any puzzle file with the official checker:

```bash
uv run python starter/check_puzzle.py path/to/puzzle.json
```

## How it works

**News.** Articles come from [Common Crawl's news archive](https://commoncrawl.org/blog/news-dataset-available), which is free and needs no account. `fetch` reads equal slices of every archive file for the day and keeps pages from a fixed list of recognised outlets, mainly Indian. It then drops paywalled pages, other languages, repeats, adverts and things like horoscopes and ticket guides. Each day ends up with 12 articles for each main topic and 4 others, with at most 5 from one outlet per topic where possible. Published archive files are not edited, so anyone can rebuild the same articles for as long as Common Crawl keeps them online.

**Finding answers.** The model reads the start of each article and names a story and a word. Code checks the rest: the word must really be in that story, be a single word of 4 to 9 letters, be in the headline or mentioned at least twice, and not be the subject of a story in another topic.

**Writing clues.** Clues are written after the grid is chosen, for its 8 words only, which saves more than half the tokens. Each word gets a clue and a spare. The model writes each clue as two parts, a plain definition and a news detail, and code joins them, so a clue always says what the answer is. Code refuses clues that contain any answer, a close relative of it or the rest of its name ("Virat" for KOHLI), run past 18 words, or use a name or number that is not in the article. A word with no working clue is swapped out.

**Playing.** The player guesses every open clue and says how sure it is, then plays its surest guess that fits. It is told straight away if it was right. Right answers fill in crossing letters, and it stops at its miss limit.

**Learning.** After each round the creator changes itself in three ways, all in code and saved in `state/policy_round_N.json`:

1. **It updates its solve rates.** It keeps its own estimate of how likely each reader is to solve a word. The estimate depends on whether the reader saw the full article, whether the clue is easy or hard, whether the answer was in a headline, and (for easy clues) whether the answer is one part of a longer name, such as KOHLI. Words never reached because a reader gave up are left out.
2. **It changes the mix.** The next puzzle is chosen with the new rates, so the number of easy and hard clues and the topics shift by themselves.
3. **It edits its own lessons.** The model sees each clue, what was expected, and every guess the readers made. It can then make up to 2 edits to a list of at most 6 lessons for the clue writer. Code refuses a lesson that names something from the puzzle, gives hints about letters, repeats another, or is about a clue level that round did not have. If lessons ever make a puzzle impossible, they are withdrawn and the log says so.

**Choosing a puzzle.** The creator builds up to 1,000 valid grids and works out the exact chance that each reader lands on 5 or 6. It picks the best one, with two rules: every reader gets at least one word from their own topic, and every word must be one that somebody is likely to solve. It never tests a puzzle on the real player first.

**Models.** The creator is `gpt-oss-120b` on Groq's free tier (200,000 tokens and 100 calls a day). A day's puzzle costs about 16,000 tokens. When a limit is used up, the run waits, and finished calls are never paid for twice. The player is `qwen3:8b`, running locally in Ollama with temperature 0 and pinned weights. Using two different models means the creator can't simply agree with itself.

**Safeguards**
- Every puzzle must pass the official checker before it is played or saved.
- The player's prompts only ever contain clues, lengths and known letters. A clue that contains any answer in the puzzle is refused.
- A hash covers the player's prompts, settings, model and code. If any of them change, the player refuses to run.
- Article text and saved model replies are never committed. The creator sends article text to its model provider; the player reads it locally. Copyright stays with the publishers, and puzzles carry only a headline and a link.

## Project layout

```
starter/              the official checker and sample, never edited
src/crossword/
  cli.py, doctor.py   commands
  config.py           every fixed setting, including dates and models
  checker.py          runs the official checker as a gate
  models.py, text.py  puzzle format and shared text rules
  llm/                model client, saved replies, rate limits
  news/               archive reader, page cleaning, topics, picking a day's articles
  player/             the frozen player and the rules of play
  creator/            answers, clues, grid builder, player model, simulator, optimiser, lessons
  loop.py             the training loop
  improvement_log.py  writes the log
  evaluate.py         trained against untrained, and the final puzzles
  report.py           the results tables
tests/
state/                what the creator knew after each round
runs/                 every puzzle, with its predictions and plays
outputs/              the final puzzles and the report
```

## Dates

All days are calendar days in India (IST), and the four groups never overlap.

| Used for | Days |
|---|---|
| Development | 18–21 Dec 2026 |
| Training, one round per day | 22, 23, 24, 26, 27 Dec 2026 |
| Comparing the trained creator with an untrained one | 28–30 Dec 2026 |
| Final puzzles | 31 Dec 2026, 1 and 2 Jan 2027 |

## Assumptions

- A story belongs to the IST day it was published. A day can be fetched once the archive has caught up, by about 8 am IST the next morning.
- The cleaning rules were tuned on the development days. An early feasibility sample that also included 22, 24 and 27 Dec and 1 Jan prompted a few generic filters for pages that are not news, such as puzzle hints and ticket guides.
- A story's topic is the section its outlet filed it under. City news, health, education and lifestyle count as `other`.
- Each reader gets one attempt per word and never goes back to a miss. The checker would allow more.
- A guess that cannot fit (wrong length or clashing letters) gets one retry, then counts as an empty guess. The puzzle format has no room for rejected guesses, so `play --out FILE` saves them beside it in a `.moves.jsonl` file.
- `gave_up` is true when the miss limit is reached, even on the last word. The official checker requires this.
- Stories outside the three main topics are headline-only for every reader.
- An answer that is also the subject of a story in another main topic is dropped, because it would be easier than its topic suggests.
- The creator reads the first 180 words of each story (fewer on a day with very long ones), while the player reads up to 450. This keeps each call inside Groq's 8,000 tokens a minute.
- Accents are ignored, so BEYONCE is the answer for "Beyoncé". A clue containing "Beyoncé" counts as giving that answer away, although the official checker would allow it.
- Predictions are saved before a puzzle is played. The submitted puzzles use seed 0 and are made once, so there is no picking of a better-looking one.
- Splitting off parts of names was added after practice runs on the development days, before the official training. Those answers start at the same rate as the rest, so the untrained creator treats them alike and any difference is learned from plays.
- An answer counts as part of a name if its article prints it next to another capitalised word. Headlines In Title Case cause a few false alarms.
- "Untrained" means the creator exactly as it was before round 1: the starting solve rates and no lessons. Both creators choose from the same answers each day.
- The creator's odds assume the player tries its likeliest words first and that words are solved independently.
- Code can check that a clue's names and numbers come from the article, but not that every statement is true. Clues are never edited by hand, so a wrong one is reported instead.
- "Somebody is likely to solve it" means at least one reader has a predicted chance of 50% or more.
