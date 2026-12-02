# Model card: plan1-jepa-r2, a planning agent trained over two DAgger rounds

- **Name:** plan1-jepa-r2 (uncover the board, judge the position after each legal move; no search)
- **Tournament device:** cpu
- **Core model:** `model.py` `PlanNet(in_planes=22, channels=96, blocks=4, latent_channels=16, plan_steps=1, value_weight=5.0)`.
  An encoder turns what the agent can see into a map of 16 numbers per square; a small network
  uncovers the whole board from it (hidden squares included); for every legal move, another
  network predicts the whole board after that move. A policy head scores each after-board as a
  likely good move, and a value head estimates how good it is for the agent (0 lost, 1 won).
  The agent plays the move with the highest policy log-probability + 5 x value.
- **Parameters:** 806,466 as counted by `python -m fow.params submission`
- **Weight files and SHA-256:** `weights/model.safetensors`, `e7fde346b43b7f3d406710e9a2747217949919709080ac6305a5364566aa6ce8`
- **Input:** 22 planes; see `features.py` (same encoding as the course baseline)
- **Compute per move:** mean 1.55e8 FLOPs, max 1.9e8 (budget 1e12), measured by `fow.validate`
- **Training data (756,291 positions), all labelled with full-board Stockfish 19** (teacher move at
  5,000 nodes; for 4 candidate moves the real board after the move, Stockfish's evaluation of it at
  2,000 nodes converted to 0..1, and the real board after Stockfish's best reply):
  - 323,310 positions from 16,000 games between reference bots (the course generator's games).
  - 162,135 positions from DAgger round 1: entry-3's agent played 8,000 games against
    `bot:guess-sf-32x4000`; only its own positions kept, its own move played.
  - 270,846 positions from DAgger round 2: a 96-channel model trained on the two sets above played
    10,000 games with 4 random opening moves, half against itself (both sides kept) and half against
    `bot:guess-sf-16x1000`, `32x4000`, `64x2000` and `8x16000`.
- **Training:** `jepa/train_plan.py --plan-steps 1 --aux jepa --channels 96 --epochs 8 --seed 0` (AdamW,
  one-cycle learning rate 2e-3, batch 256). Losses: imitation of the teacher move (policy), soft
  cross-entropy to the Stockfish value (value), and a JEPA loss on hidden squares (the uncovered board
  now and after each candidate move must match an EMA target encoder's map of the real board).
- **Training compute:** MacBook Air (Apple Silicon). Data: 62 min + 3 h 33 min + 2 h 47 min on 8 CPU
  workers; training on the Apple GPU: about 30 min (first model), 70 min (second model), 88 min (final).
- **Validation (held-out positions):** policy matches the teacher's move 41.8%; the value head agrees
  with Stockfish that the teacher move beats a random candidate 90.9% of the time.
- **Local rating:** 1441 [1422, 1459] from 3,000 games (1,000 each) against bot:greedy,
  bot:guess-sf-4x500 and bot:guess-sf-16x1000 with `--seed 2`; scores out of 1,000: 892, 901, 810.
  With the same seed: entry-4 1396, the round-1 96-channel model 1421.
- **Head-to-head (`jepa/match.py`, random openings, colors swapped):** +98 Elo [+87, +108] against
  entry-4; +20 Elo [+13, +27] against the same model trained without the JEPA loss.
- **How to reproduce:** `bash reproduce.sh` (see `REPRODUCE.md`), about 9.7 hours on a MacBook Air.
