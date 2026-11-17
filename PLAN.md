# Project plan

- **Name:** Moin Palekar
- **GitHub username:** Moin-Palekar
- **Repository is private, with @3rdAT, @Slash0BZ and cse598topicsintrodlasu-bz as collaborators:** yes

> Written Nov 16 to 17. The repository was created on Nov 15 (see JOURNAL.md for why it started late).

## 1. The baseline, reproduced

Commit 1ea4d67, on a MacBook Air (Apple Silicon, CPU), Stockfish 19 for the reference bots:

`python -m fow.arena submission bot:greedy bot:guess-sf-4x500 --games 100 --workers 4`

| Opponent | Score (baseline) | Notes |
|---|---|---|
| bot:greedy | 77 / 100 | all games ended by king capture |
| bot:guess-sf-4x500 | 78 / 100 | all games ended by king capture |

Local rating of the baseline: **1246** (95% interval 1193 to 1303). The course reports about 1217,
which is inside this interval.

## 2. What I will try first

### Idea 1: more training data (the checkpoint experiment)
- **What:** The same baseline network and training settings, trained on data from 4,000 games and
  on data from 16,000 games. Only the amount of training data changes. Both datasets are
  generated and labelled with the same Stockfish (version 19) and seed, so data size is the only
  difference.
- **Why I expect it to help:** More data gives more examples of situations the agent may
  encounter at test time, so it can make a more informed judgement.
- **How I will measure it:** Rate both models with `fow.arena` against bot:greedy and
  bot:guess-sf-4x500 (100 games each), and play them against each other (about 200 games).
  Compare the ratings and their 95% intervals; a difference only counts if the intervals
  separate it from noise.

### Idea 2: action-conditioned JEPA
- **What:** An encoder and a predictor trained in the JEPA framework, closely inspired by the
  action-conditioned method of the V-JEPA 2-AC paper. The encoder turns the fogged observation
  into a latent. The predictor takes that latent and a candidate move, and predicts the latent of
  the next position. During training, a target encoder (a slowly updated copy of the encoder)
  encodes the real next observation, and the predictor learns to match it. A small scoring head
  reads each predicted latent and scores it; it is trained so that Stockfish's chosen move gets
  the highest score. At test time, when it is the agent's turn, the predictor predicts the next
  latent for every legal move, the scoring head ranks them, and the agent plays the best one.
- **Why I expect it to help:** The predictor works in latent space, so it can focus on the
  predictable aspects of the next position instead of reconstructing every detail. In a new
  situation it should predict what is likely to happen based on the mechanics of the game rather
  than the noise of the data.
- **How I will measure it:** The same network trained with and without the JEPA prediction loss,
  everything else equal, both rated against the reference bots and against each other over a
  few hundred games with 95% intervals. The better model from Idea 1 is the reference point.
  A later variant: the target encoder sees the full real board during training.

## 3. Compute plan

- Data generation and small trainings: my MacBook Air (CPU). Hours are logged in JOURNAL.md and MODEL.md.
- Larger trainings: Google Colab or Sol (`-q class`, within the 960 GPU-minute limit).
- Before the final entry: run `reproduce.sh` from a fresh clone on Sol, as POLICIES.md asks.
  The pipeline must stay at hours, not days.

## 4. Risks and questions

- JEPA may not outperform the baseline. I have been reading JEPA papers lately, and I'm curious
  to see how broadly its gains over traditional methods apply. This is a new domain to see it
  work in, so whether it fails or not, the results will be interesting.
- The training labels still come from Stockfish seeing the full board, so the agent may learn
  moves that only make sense with full information. JEPA does not fix this by itself.