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
| Player model, exact simulator, puzzle optimiser | Built, tested on made-up players only |
| News fetching (`fetch`) | Next |
| Finding answers and writing clues | Not built yet |
| `train`, `baseline`, `evaluate`, `final`, `report` | Not built yet |

There are no real training results yet.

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

Run the tests. These need no keys, no Ollama and no internet.

```bash
uv run pytest -q
```

### Keys

News and puzzle writing need two keys. Copy the example file, fill it in, then check everything:

```bash
cp .env.example .env
uv run python -m crossword doctor
```

| Variable | For |
|---|---|
| `NEWSAPI_AI_KEY` | News articles from [NewsAPI.ai](https://newsapi.ai) |
| `CEREBRAS_API_KEY` | The creator's model |
| `GROQ_API_KEY` | Optional fallback for the creator. Set `CREATOR_PROVIDER=groq` to use it |

`doctor` never prints a key, and `.env` is never committed.

## Commands

| Command | What it does |
|---|---|
| `doctor` | Checks the keys, the models and the starter files |
| `play --puzzle FILE` | Plays a puzzle and runs the official checker on the result |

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

**Playing.** The player guesses every open clue and says how sure it is, then plays its surest guess that fits. It is told straight away if it was right. Right answers fill in crossing letters, and it stops at its miss limit.

**Learning.** The creator keeps its own estimate of how likely each reader is to solve a word. The estimate depends on three things: whether the reader saw the full article, whether the clue is easy or hard, and whether the answer was in the headline. After each round it updates these estimates from the plays. Words never reached because a reader gave up are left out.

**Choosing a puzzle.** The creator builds up to 1,000 valid grids and works out the exact chance that each reader lands on 5 or 6. It picks the best one, with two rules: every reader gets at least one word from their own topic, and every word must be one that somebody is likely to solve. It never tests a puzzle on the real player first.

**Models.** The creator is `gpt-oss-120b` on Cerebras. The player is `qwen3:8b`, running locally in Ollama with temperature 0 and pinned weights. Using two different models means the creator can't simply agree with itself.

**Safeguards**
- Every puzzle must pass the official checker before it is played or saved.
- The player's prompts only ever contain clues, lengths and known letters. A clue that contains any answer in the puzzle is refused.
- A hash covers the player's prompts, settings, model and code. If any of them change, the player refuses to run.
- Article text and saved model replies stay on your machine and are never committed.

## Project layout

```
starter/              the official checker and sample, never edited
src/crossword/
  cli.py, doctor.py   commands
  config.py           every fixed setting, including dates and models
  checker.py          runs the official checker as a gate
  models.py, text.py  puzzle format and shared text rules
  llm/                model client, saved replies, rate limits
  news/               one day's articles
  player/             the frozen player and the rules of play
  creator/            grid builder, player model, simulator, optimiser
tests/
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

- A story belongs to the IST day it was published.
- Each reader gets one attempt per word and never goes back to a miss. The checker would allow more.
- A guess that cannot fit (wrong length or clashing letters) gets one retry, then counts as an empty guess. Rejected guesses are not part of the puzzle file.
- `gave_up` is true when the miss limit is reached, even on the last word. The official checker requires this.
- Stories outside the three main topics are headline-only for every reader.
- Accents are ignored, so BEYONCE is the answer for "Beyoncé". A clue containing "Beyoncé" counts as giving that answer away, although the official checker would allow it.
- The creator's odds assume the player tries its likeliest words first and that words are solved independently.
- "Somebody is likely to solve it" means at least one reader has a predicted chance of 50% or more.
