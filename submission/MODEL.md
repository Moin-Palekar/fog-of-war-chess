# Model card: plan1-jepa, a planning agent that uncovers the hidden board

- **Name:** plan1-jepa (uncover the board, judge the position after each legal move; no search)
- **Tournament device:** cpu
- **Core model:** `model.py` `PlanNet(in_planes=22, channels=64, blocks=4, latent_channels=16, plan_steps=1, value_weight=5.0)`.
  An encoder turns what the agent can see into a map of 16 numbers per square; a small network
  uncovers the whole board from it (hidden squares included); for every legal move, another
  network predicts the whole board after that move. A policy head scores each after-board as a
  likely good move, and a value head estimates how good it is for the agent (0 lost, 1 won).
  The agent plays the move with the highest policy log-probability + 5 x value.
- **Parameters:** 430,402 as counted by `python -m fow.params submission`
- **Weight files and SHA-256:** `weights/model.safetensors`, `c00afb7eba8dc3787e6225d60cba300c3b70412f70d27b5edd415fdbbc7ca5ac`
- **Input:** 22 planes; see `features.py` (same encoding as the course baseline)
- **Compute per move:** mean 1.06e8 FLOPs, max 1.44e8 (budget 1e12), measured by `fow.validate`
- **Training data:** 323,310 positions from 16,000 games between reference bots (the same games and
  teacher labels as the course generator), each labelled with full-board Stockfish 19 at 5,000
  nodes, plus, for 4 candidate moves per position, the real board after the move, Stockfish's
  evaluation of it (2,000 nodes, converted to 0..1) and the real board after Stockfish's best reply
  (`jepa/generate_data.py --games 16000 --workers 8 --seed 0 --plan-nodes 2000`). The exact data
  depends on `--workers 8`.
- **Training:** `jepa/train_plan.py --plan-steps 1 --aux jepa --epochs 8 --seed 0` (AdamW, one-cycle
  learning rate 2e-3, batch 256). Losses: imitation of the teacher move (policy), soft
  cross-entropy to the Stockfish value (value), and a JEPA loss on hidden squares (the uncovered
  board now and after each candidate move must match an EMA target encoder's map of the real board).
- **Training compute:** MacBook Air (Apple Silicon). Data generation 62 minutes on 8 CPU workers;
  training about 29 minutes on the Apple GPU (mps).
- **Validation (held-out positions):** policy matches the teacher's move 40.7%; the value head agrees
  with Stockfish that the teacher move beats a random candidate 90.9% of the time.
- **Local rating:** 1339, 95% interval [1324, 1354], from 3,000 games (1,000 each) against bot:greedy,
  bot:guess-sf-4x500 and bot:guess-sf-16x1000 with `--seed 1`; 1336 [1308, 1364] from 900 games with
  seed 0. The same 3,000-game command on the rebuilt agent gave 1320 [1307, 1331]: the agent's moves
  are deterministic, but the Stockfish-based bots are not exactly repeatable between runs. The 16K baseline (entry-2) scored 1295 [1282, 1306] in the same 3,000-game rating.
- **How to reproduce:** `bash reproduce.sh` (see `REPRODUCE.md`). From a fresh clone on the same
  MacBook Air it took 70 minutes and rebuilt these weights byte-identically (same SHA-256). On other
  GPUs training may not be bit-identical; then check the rebuild by its rating.
