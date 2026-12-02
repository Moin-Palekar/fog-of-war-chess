# Model card: plan1-jepa-dag, a planning agent trained on its own games (DAgger)

- **Name:** plan1-jepa-dag (uncover the board, judge the position after each legal move; no search)
- **Tournament device:** cpu
- **Core model:** `model.py` `PlanNet(in_planes=22, channels=64, blocks=4, latent_channels=16, plan_steps=1, value_weight=5.0)`.
  An encoder turns what the agent can see into a map of 16 numbers per square; a small network
  uncovers the whole board from it (hidden squares included); for every legal move, another
  network predicts the whole board after that move. A policy head scores each after-board as a
  likely good move, and a value head estimates how good it is for the agent (0 lost, 1 won).
  The agent plays the move with the highest policy log-probability + 5 x value. Same architecture
  and settings as entry-3; only the training data differs.
- **Parameters:** 430,402 as counted by `python -m fow.params submission`
- **Weight files and SHA-256:** `weights/model.safetensors`, `894285f0461258b9c9739bca3f752060949d1686bd32ffa2af120da8be419008`
- **Input:** 22 planes; see `features.py` (same encoding as the course baseline)
- **Compute per move:** mean 1.1e8 FLOPs, max 1.64e8 (budget 1e12), measured by `fow.validate`
- **Training data (485,445 positions):**
  - 323,310 positions from 16,000 games between reference bots (the course generator's games and
    teacher labels), `jepa/generate_data.py --games 16000 --workers 8 --seed 0 --plan-nodes 2000`.
  - 162,135 positions from 8,000 games in which entry-3's agent (plan1-jepa, trained on the data
    above) played `bot:guess-sf-32x4000` (rated about 1308 in a small round robin). Only the agent's
    own positions are kept, and the agent's own move is played (DAgger):
    `--games 8000 --workers 8 --seed 1 --plan-nodes 2000 --agent <entry-3 agent> --opponent bot:guess-sf-32x4000 --keep 1.0`.
  - Every position is labelled with full-board Stockfish 19 (teacher move at 5,000 nodes), and for 4
    candidate moves the real board after the move, Stockfish's evaluation of it (2,000 nodes,
    converted to 0..1) and the real board after Stockfish's best reply. The exact data depends on
    `--workers 8`.
- **Training:** `jepa/train_plan.py --plan-steps 1 --aux jepa --epochs 8 --seed 0` (AdamW, one-cycle
  learning rate 2e-3, batch 256). Losses: imitation of the teacher move (policy), soft
  cross-entropy to the Stockfish value (value), and a JEPA loss on hidden squares (the uncovered
  board now and after each candidate move must match an EMA target encoder's map of the real board).
- **Training compute:** MacBook Air (Apple Silicon). Data: 62 minutes plus 3 h 33 min on 8 CPU
  workers; training: about 30 minutes (first model) plus 44 minutes (final model) on the Apple GPU.
- **Validation (held-out positions, both data sets):** policy matches the teacher's move 42.4%; the
  value head agrees with Stockfish that the teacher move beats a random candidate 92.2% of the time.
- **Local rating:** 1395 [1376, 1405] (`--seed 1`) and 1396 [1377, 1414] (`--seed 2`), each from 3,000
  games (1,000 each) against bot:greedy, bot:guess-sf-4x500 and bot:guess-sf-16x1000. Entry-3 rated
  1330 [1316, 1344] in the same `--seed 2` session. Score out of 1,000 with seed 2: greedy 858,
  guess-sf-4x500 874, guess-sf-16x1000 778 (entry-3: 832, 834, 676).
- **Against the same model trained without the JEPA loss:** head-to-head from random openings, each
  played twice with colors swapped (`jepa/match.py`): +10 Elo [-5, +24] on 1,000 openings, then
  **+10 Elo [+3, +18] on 4,000 new openings** (4,093 wins, 51 draws, 3,856 losses): a small but
  measurable edge for JEPA, matching +9 and +11 in the bot ratings.
- **How to reproduce:** `bash reproduce.sh` (see `REPRODUCE.md`). From a fresh clone on the MacBook Air
  the whole chain reproduced byte-identically: entry-3's model (`c00afb7e...`), the same 162,135 DAgger
  positions, and these final weights (`894285f0...`); the rebuild rated 1385 [1366, 1402].
