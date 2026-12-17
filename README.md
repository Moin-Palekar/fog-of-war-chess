# Uncovering the Hidden Board: a JEPA Planning Agent for Fog-of-War Chess

A small neural network (806K parameters) that plays Fog-of-War chess, a version of chess where you
only see your own pieces and the squares they can move to. It learns to infer the hidden board
from what it can see, imagines the board after each candidate move, and judges which move is best.

Built for CSE 598 Introduction to Deep Learning at Arizona State University (Fall 2026), on the
course's game framework. Full write-up: [report.pdf](report.pdf).

![Elo against the reference bots at each stage, from 1295 to 1441](report/figures/fig1_progression.png)

## Results

- **1441 Elo** (95% interval 1422 to 1459) against the course's reference bots, up from **1246**
  for the course baseline in my rerun.
- **10th of 34** in the final class tournament.
- **806,466 parameters**, about 1.6×10⁸ operations per move (0.016% of the course compute limit).
- **Reproducible:** `reproduce.sh` rebuilds the final model from a fresh clone, bit for bit
  identical, in about 11 hours on a MacBook Air.

| Agent | Params | Elo vs bots | Notes |
|---|---:|---|---|
| Course baseline (my rerun) | 314,057 | 1246 (1193 to 1303) | course reports about 1217 |
| entry-2: baseline, 16K games | 314,057 | 1295 (1282 to 1306) | pre-tournament: 19th of 31 |
| entry-3: planning + uncovering | | 1330 | |
| entry-4: + DAgger round 1 | | 1396 | |
| wider model (96 channels), round 1 | | 1421 | +14 head-to-head vs entry-4 |
| entry-5 without uncovering | | 1410 | the control for entry-5 |
| **entry-5: + DAgger round 2** | **806,466** | **1441 (1422 to 1459)** | **+98 head-to-head vs entry-4** |

## The problem

In Fog-of-War chess there is no check: you win by capturing the enemy king. Calculating moves is
not the hard part. Working out where the hidden enemy pieces probably are, and what they can do to
you, is.

## How it works

The network ("PlanNet") has four small convolutional parts:

1. An **encoder** turns what the agent can see (22 planes of 8×8) into a board map: 16 numbers
   per square.
2. An **uncover head** predicts what the true board looks like, hidden pieces included.
3. An **after-move network** takes the board map and one candidate move and predicts the board
   map after that move. It runs once for every legal move.
4. A **policy head** scores each move, and a **value head** estimates the chance of winning from
   each imagined after-move board.

Each legal move gets `score = policy log-probability + 5 × win chance`, and the agent plays the
highest score. The lookahead is one move deep, through the network's own imagined boards.

**Training.** The agent learns from Stockfish, which sees the whole board, through three signals:
copy the teacher's move, match the teacher's evaluation of each move's result, and uncover the
hidden board. Uncovering is a JEPA-style objective: a slowly updated copy of the encoder describes
the true board, and the network learns to predict that description only on squares hidden from it,
both now and after each candidate move.

**Data.** Three rounds, each training a fresh model on all data so far: 16,000 games between the
course's reference bots, then two rounds of DAgger, where the agent plays (against a strong bot,
then against itself and four different bots) and the teacher labels every position it reaches.
756,291 positions in total.

## What I found

- **Uncovering alone did not help.** A linear probe showed it worked (hidden pieces identified
  48.3% of the time with uncovering vs 36.4% without), but playing strength did not change. All
  versions copy a teacher that sees the whole board, and knowing more about hidden pieces does not
  help copy decisions made with full information. That led me to add planning.
- **With planning, uncovering wins every time.** Against the identical model without it,
  head-to-head: +10, +14 and +20 Elo across three stages, all with intervals above zero.
- **Why: without uncovering, the planning silently stops working.** On 11,296 fresh positions, the
  imagined board changed between candidate moves by 0.069 with uncovering and 0.003 without, and
  the predicted win chance differed between moves by 0.059 vs 0.000 (true difference 0.087). The
  model without it effectively plays by policy alone.
- **DAgger was the biggest single gain:** +66 Elo from one round.
- **What still beats it: pieces it cannot see.** In 1,000 games against the strongest reference
  bot, it never missed a king capture in 18,413 moves, and every one of its 177 losses came from an
  enemy piece it could not see, mostly long-range queens, rooks and bishops.

## Evaluation

- **Rating:** 1,000 games against each of three reference bots (3,000 games), Elo with a 95%
  interval. Repeated runs differ by about 20 Elo, so big decisions were re-rated on fresh games.
- **Head-to-head:** two of my agents play from the same random openings with both colours, the
  most precise comparison.
- **One change at a time:** every comparison changes exactly one thing.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[baseline]"
bash scripts/get_stockfish.sh    # then run the export line it prints

# play the final agent against the reference bots
python -m fow.arena submission bot:greedy bot:guess-sf-4x500 bot:guess-sf-16x1000 --games 20

# check the submission (size, legality, compute)
python -m fow.validate submission

# rebuild the final model from scratch (about 11 hours on a MacBook Air)
bash reproduce.sh
```

Details: [REPRODUCE.md](REPRODUCE.md). Model, device and weight checksum:
[submission/MODEL.md](submission/MODEL.md).

## Repository

| Path | What it is |
|---|---|
| `submission/` | the final agent (entry-5) |
| `jepa/` | my model, training, data generation and analysis code |
| `reproduce.sh`, `REPRODUCE.md` | the full pipeline from scratch |
| `JOURNAL.md` | every experiment, in order |
| `report.pdf` | the final report |
| `fow/`, `agents/`, `baselines/`, `docs/` | the course framework: rules engine, reference bots, baseline, rules and policies |

The final entry is release
[entry-5](https://github.com/Moin-Palekar/fog-of-war-chess/releases/tag/entry-5) (commit
141df5f); later commits only add the report and documentation.

## Limitations and next steps

- One training run per model; the uncovering trend needs repeated runs with different seeds.
- Size, data and opponents changed together between stages, so their effects are not separated.
- Hidden long-range attackers are the main weakness.
- Untested: direct supervision of hidden pieces combined with planning, and a two-move lookahead
  (plan2) trained with DAgger.
- The agent is small and rated only against the course bots. The strongest Fog-of-War AI,
  Obscuro (Zhang and Sandholm, ICLR 2026), is superhuman and uses a much heavier search.

## Credits

The game framework, reference bots, baseline and the original assignment (now in
[docs/COURSE_README.md](docs/COURSE_README.md)) are from the CSE 598 course staff at ASU. AI use
is disclosed in [AI_USE.md](AI_USE.md).
