# Improvement log

Written by `python -m crossword train` after every round. Nothing here is edited by hand.

- Goal: each reader solves 5 or 6 of the 8 words.
- Creator: `groq/openai/gpt-oss-120b`. It starts untrained and learns only from plays of puzzles it has already published.
- Player: frozen, fingerprint `2efe5af7c851`. It is checked again before every round.

| Round | News | sports_fan | entertainment_fan | current_affairs_fan | In target | Average miss | Prediction error | Same words, untrained |
|---|---|---|---|---|---|---|---|---|
| 1 | 22 Dec 2026 | 5.4 → **5**, gave up | 5.3 → 3, gave up | 5.2 → **5** | 2 of 3 | 1.0 words | 0.294 | 0.294 |
| 2 | 23 Dec 2026 | 4.9 → **5** | 5.6 → 2, gave up | 5.2 → 4 | 1 of 3 | 1.6 words | 0.286 | 0.344 |
| 3 | 24 Dec 2026 | 5.3 → **5**, gave up | 5.1 → **6** | 5.2 → **5** | 3 of 3 | 0.5 words | 0.239 | 0.254 |
| 4 | 26 Dec 2026 | 4.9 → 2, gave up | 5.1 → 4, gave up | 5.3 → **5** | 1 of 3 | 1.4 words | 0.271 | 0.284 |
| 5 | 27 Dec 2026 | 5.0 → **5** | 5.3 → 4 | 5.4 → 3 | 1 of 3 | 1.2 words | 0.310 | 0.291 |

"5.4 → 7" means the creator expected 5.4 words and the reader solved 7. **Bold** is in target. Prediction error is the Brier score of the chance given to each word before the play: 0 is perfect and 0.25 is a coin flip. The last column scores the untrained creator's beliefs on the same words, so an easy or hard news day cannot explain a gap between the two.

## Round 1: news of 22 Dec 2026

Puzzle `train-1-2026-12-22`: 6 easy and 2 hard clues. Each cell shows the chance the creator gave, then what happened.

| Word | Clue | Level | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|---|---|
| 1A FIRE | Destructive blaze, hit Maruti Suzuki supplier, may cut 35,000 cars | easy | 75%, solved | 75%, solved | 85%, solved |
| 2D RAUT | Shiv Sena MP, slams new immigration rules as political stunt | easy | 75%, missed (RANJ) | 75%, missed (RAJP) | 85%, solved |
| 3D MARVEL | Comic-book film studio, test screenings forced re-edits of Holland’s Spider-Man sequel | hard | 15%, solved | 65%, solved | 15%, solved |
| 4D SEBI | India’s market regulator, relaxes foreign investor disclosure rules to boost flows | easy | 75%, solved | 75%, solved | 85%, solved |
| 5A CENTURY | Fastest BBL hundred, Fraser-McGurk scores 32-ball ton, shatters record | easy | 85%, missed (no guess) | 75%, missed (no guess) | 75%, missed (no guess) |
| 6D ASHES | Long-standing cricket rivalry, Kiwi mastermind’s career shift fuels England’s hopes | easy | 85%, solved | 75%, missed (INDIA) | 75%, missed (no guess) |
| 7A SPICEJET | Indian low-cost airline, Parliament probes its prolonged financial crisis | easy | 75%, missed (no guess) | 75%, not reached | 85%, solved |
| 8A SHARJAH | UAE venue for Afghan league, all 20 matches shifted there after schedule change | hard | 65%, solved | 15%, missed (no guess) | 15%, missed (no guess) |

**What the creator concluded:** EASY clues were missed because their definitions did not make the answer obvious, causing readers to guess related words. The HARD MARVEL clue gave too much away, letting headline‑only readers solve it.

**What it changed**

- Added lesson R1.1: EASY clues: Make the definition part directly name the answer or a clear synonym, not just a description, so the answer is obvious from the clue alone (seen in: CENTURY, RAUT, ASHES)
- Added lesson R1.2: HARD clues: Avoid generic facts that let solvers infer the answer from the headline; use story‑specific details that only readers of the article would know (seen in: MARVEL)
- Its belief about each reader's chance of solving a word:

| Kind of word | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|
| Read the story, easy clue | 85% → 79% | 85% → 83% | 85% → 86% |
| Read the story, easy clue, answer is part of a name | 85% → 87% | 85% → 87% | 85% → 88% |
| Read the story, hard clue | 65% → 75% | 65% → 75% | 65% → 72% |
| Headline only, easy clue, answer in a headline | 75% → 60% | 75% → 57% | 75% → 53% |
| Headline only, easy clue, answer in a headline and part of a name | 75% → 55% | 75% → 55% | 75% → 60% |
| Headline only, hard clue, answer not in a headline | 15% → 32% | 15% → 25% | 15% → 30% |

## Round 2: news of 23 Dec 2026

Puzzle `train-2-2026-12-23`: 8 easy and 0 hard clues. Each cell shows the chance the creator gave, then what happened.

| Word | Clue | Level | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|---|---|
| 1A KAPOOR | Film star who said he can’t fake English, declined to translate for Rishikanth and Sananth | easy | 55%, missed (KARANR) | 87%, not reached | 60%, missed (KARANR) |
| 1D KONKANI | Language tied to Goa’s identity, activists warn against Marathi as second official language | easy | 60%, solved | 57%, solved | 86%, solved |
| 2D REINDEER | Animals pulling Santa’s sleigh, cleared by USDA for global Christmas Eve journey | easy | 50%, solved | 83%, solved | 50%, solved |
| 3D GHOSHAL | Bollywood playback singer, to perform Unstoppable Tour in Kolkata on Dec 26 | easy | 55%, missed (SHREYAG) | 87%, missed (SHREYAG) | 60%, missed (no guess) |
| 4A CHINAKURI | West Bengal coal-mine site of a deadly blast, government announced ₹99 lakh compensation per family | easy | 60%, solved | 57%, not reached | 86%, solved |
| 5A OSCAR | Prestigious accolade highlighted in Eastwood’s death notice, cited among his Unforgiven and Million Dollar Baby wins | easy | 60%, solved | 83%, missed (no guess) | 53%, solved |
| 6A JAVIA | Indian tennis player receiving a wildcard, secured final spot for Bengaluru Open 2027 | easy | 87%, missed (no guess) | 55%, missed (no guess) | 60%, missed (no guess) |
| 7A DHIR | India all-rounder fined for on-field conduct, sent aggressive send-off to Kamindu Mendis in Rajkot | easy | 87%, solved | 55%, missed (no guess) | 60%, missed (no guess) |

**What the creator concluded:** Easy clues were missed because the definition was too vague, leading solvers to guess partial names.

**What it changed**

- Changed lesson R1.1 from "EASY clues: Make the definition part directly name the answer or a clear synonym, not just a description, so the answer is obvious from the clue alone" to "EASY clues: Include a unique identifier (role, profession, title) in the definition so the answer is unmistakable"
- Its belief about each reader's chance of solving a word:

| Kind of word | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|
| Read the story, easy clue | 79% → 78% | 83% → 78% | 86% → 85% |
| Read the story, easy clue, answer is part of a name | 87% → 70% | 87% → 68% | 88% → 75% |
| Headline only, easy clue, answer in a headline | 60% → 71% | 57% → 67% | 53% → 64% |
| Headline only, easy clue, answer in a headline and part of a name | 55% → 29% | 55% → 29% | 60% → 27% |
| Headline only, easy clue, answer not in a headline | 50% → 64% | 50% → 60% | 50% → 64% |

## Round 3: news of 24 Dec 2026

Puzzle `train-3-2026-12-24`: 5 easy and 3 hard clues. Each cell shows the chance the creator gave, then what happened.

| Word | Clue | Level | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|---|---|
| 1A KANE | England striker with 93 international goals, Defoe says his record may never be broken | hard | 75%, solved | 45%, solved | 45%, solved |
| 2D ARREST | Detention deemed illegal by a Delhi court, ED failed to give grounds to the accused’s family | easy | 71%, solved | 67%, solved | 85%, solved |
| 3D KING | Bollywood movie directed by Siddharth Anand, potential sequel may feature Aryan Khan | easy | 71%, missed (no guess) | 78%, solved | 64%, missed (RAAZ) |
| 4D BANKS | Public sector lenders targeted for higher foreign stakes, Government proposes raising FDI cap to 49 percent | easy | 71%, missed (no guess) | 67%, missed (no guess) | 85%, missed (no guess) |
| 5D AVENGERS | Film that out-earned Dune Part Three in India, Collected ₹19.25 crore on its seventh day | hard | 45%, solved | 75%, solved | 45%, solved |
| 6A SIPAARA | Arbaaz Khan’s newborn daughter, First public photo shared as ‘forever lil princess’ | easy | 71%, solved | 78%, solved | 64%, solved |
| 7A KISHAN | Indian wicket-keeper-batter in the series win, Scored 82 off 54 balls at Barabati Stadium | hard | 75%, missed (no guess) | 45%, missed (no guess) | 45%, missed (no guess) |
| 8A LIDAR | Remote-sensing technology using laser pulses, India to share expertise with Trinidad and Tobago | easy | 64%, solved | 60%, solved | 85%, solved |

**What the creator concluded:** Easy clue BANKS was missed because the definition was too generic, leading to guesses like FDI; hard clues KANE and KISHAN were either too obvious from headlines or lacked a unique identifier, causing over‑ or under‑solving.

**What it changed**

- Changed lesson R1.2 from "HARD clues: Avoid generic facts that let solvers infer the answer from the headline; use story‑specific details that only readers of the article would know" to "HARD clues: Avoid using headline phrasing; add a story‑only detail or unique identifier (e.g., surname) that isn’t in the headline"
- Refused by the code: change "Include a specific role or sector in the definition (e.g., “state‑owned banks”) so the answer is unmistakable": BANKS names something from this puzzle, so it would not help on another day
- Its belief about each reader's chance of solving a word:

| Kind of word | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|
| Read the story, easy clue | 78% → 78% | 78% → 80% | 85% → 83% |
| Read the story, hard clue | 75% → 70% | 75% → 75% | 72% → 71% |
| Headline only, easy clue, answer in a headline | 71% → 65% | 67% → 62% | 64% → 60% |
| Headline only, easy clue, answer not in a headline | 64% → 71% | 60% → 69% | 64% → 69% |
| Headline only, hard clue, answer in a headline | 45% → 57% | 45% → 54% | 45% → 56% |

## Round 4: news of 26 Dec 2026

Puzzle `train-4-2026-12-26`: 6 easy and 2 hard clues. Each cell shows the chance the creator gave, then what happened.

| Word | Clue | Level | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|---|---|
| 1A TRINIDAD | Island nation in the Caribbean, withdraws diplomats from Havana amid US tension | easy | 65%, missed (no guess) | 62%, missed (no guess) | 83%, solved |
| 1D TRIPURA | Northeastern Indian state, concedes 31 runs in over with five sixes | easy | 78%, not reached | 62%, missed (no guess) | 60%, missed (no guess) |
| 2D ITAT | Income-tax appellate tribunal, removed ₹21.08 lakh expense addition after appeal | easy | 29%, solved | 29%, solved | 75%, solved |
| 3D MONSTER | Upcoming Salman Khan action film, set for release on 27 May 2027 | easy | 65%, missed (no guess) | 80%, solved | 60%, solved |
| 4A POTTER | Film series about a wizarding school, new HBO adaptation cast Dominic McLaughlin | hard | 57%, missed (no guess) | 75%, missed (no guess) | 56%, missed (no guess) |
| 5A TURKISH | Country’s chess federation hiring foreign coach, Ramesh to train team for 2027 European championship | easy | 78%, not reached | 62%, missed (no guess) | 60%, missed (no guess) |
| 6D KING | Bollywood action film starring Shah Rukh Khan, removed Durga-pandal sequence after fan backlash | hard | 57%, not reached | 75%, solved | 56%, solved |
| 7A CYLINDER | Container for LPG gas, new 10-kg version costs Rs 1,096.50 in Delhi | easy | 71%, solved | 69%, solved | 83%, solved |

Words dropped because no clue passed the checks: KIDMAN (Academy, Award is not in the text)

**What the creator concluded:** Hard clues were either too vague or gave away the answer from the headline, while an easy clue lacked a clear identifier, leading to wrong guesses.

**What it changed**

- Changed lesson R1.1 from "EASY clues: Include a unique identifier (role, profession, title) in the definition so the answer is unmistakable" to "EASY clues: Add a distinctive geographic qualifier or role in the definition to make the answer unmistakable"
- Changed lesson R1.2 from "HARD clues: Avoid using headline phrasing; add a story‑only detail or unique identifier (e.g., surname) that isn’t in the headline" to "HARD clues: Avoid headline phrasing; include a story‑only detail or unique identifier not present in the headline"
- Its belief about each reader's chance of solving a word:

| Kind of word | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|
| Read the story, easy clue | 78% → 81% | 80% → 83% | 83% → 85% |
| Read the story, easy clue, answer is part of a name | 70% → 72% | 68% → 70% | 75% → 79% |
| Read the story, hard clue | 70% → 68% | 75% → 69% | 71% → 68% |
| Headline only, easy clue, answer in a headline | 65% → 54% | 62% → 50% | 60% → 50% |
| Headline only, easy clue, answer in a headline and part of a name | 29% → 38% | 29% → 38% | 27% → 33% |
| Headline only, easy clue, answer not in a headline | 71% → 76% | 69% → 75% | 69% → 73% |
| Headline only, hard clue, answer in a headline | 57% → 51% | 54% → 51% | 56% → 53% |

## Round 5: news of 27 Dec 2026

Puzzle `train-5-2026-12-27`: 7 easy and 1 hard clues. Each cell shows the chance the creator gave, then what happened.

| Word | Clue | Level | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|---|---|
| 1D FARE | Maximum price limit for airline tickets, urged by CAIT in Delhi | easy | 54%, missed (no guess) | 50%, missed (no guess) | 85%, missed (no guess) |
| 2A AVATAR | Rugged, bearded look of Salman Khan, shown in Monster teaser | easy | 76%, missed (no guess) | 83%, missed (no guess) | 73%, missed (no guess) |
| 2D AUTISM | Neurodevelopmental condition often mentioned online, cited among top neurodivergent labels | easy | 76%, solved | 83%, solved | 73%, missed (no guess) |
| 3D AUDITION | Clip singers send to TV talent shows, Vishal Dadlani asked fans to stop sending | easy | 54%, solved | 83%, solved | 50%, solved |
| 4D TIAKOLA | French rapper on Cameroon tour, concert venue crowd crush killed nine women | easy | 76%, missed (no guess) | 75%, missed (no guess) | 85%, solved |
| 5A ISAK | Swedish striker for Liverpool, goal drought discussed after Hull draw | easy | 72%, solved | 38%, missed (IREN) | 33%, missed (no guess) |
| 6A TRIBAL | Group whose rights were on parliamentary agenda, discussions followed Chhattisgarh issue | easy | 54%, solved | 50%, solved | 85%, missed (no guess) |
| 7A SHATNER | Actor who played Captain Kirk, recalled homelessness after series cancellation | hard | 51%, solved | 69%, solved | 53%, solved |

**What the creator concluded:** Easy clues AVATAR and TIAKOLA were missed because their definitions were vague, leading to unrelated guesses; the hard clue SHATNER was solved from the headline, showing it gave too much away.

**What it changed**

- Added lesson R5.1: EASY clues: State the answer’s type (e.g., venue, character, product) in the definition so it is unmistakable (seen in: AVATAR, TIAKOLA)
- Changed lesson R1.2 from "HARD clues: Avoid headline phrasing; include a story‑only detail or unique identifier not present in the headline" to "HARD clues: Do not reuse headline phrasing; add a story‑only detail or unique identifier absent from the headline"
- Its belief about each reader's chance of solving a word:

| Kind of word | sports_fan | entertainment_fan | current_affairs_fan |
|---|---|---|---|
| Read the story, easy clue | 81% → 75% | 83% → 76% | 85% → 77% |
| Read the story, easy clue, answer is part of a name | 72% → 75% | 70% → 72% | 79% → 80% |
| Read the story, hard clue | 68% → 69% | 69% → 72% | 68% → 70% |
| Headline only, easy clue, answer in a headline | 54% → 56% | 50% → 52% | 50% → 53% |
| Headline only, easy clue, answer in a headline and part of a name | 38% → 35% | 38% → 33% | 33% → 30% |
| Headline only, easy clue, answer not in a headline | 76% → 58% | 75% → 57% | 73% → 52% |
| Headline only, hard clue, answer in a headline | 51% → 57% | 51% → 55% | 53% → 58% |
