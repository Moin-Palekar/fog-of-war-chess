# jepa/

Code for the action-conditioned JEPA agent (see PLAN.md, idea 2). The agent itself lives in
`agents/jepa/`.

## The idea

- An **encoder** turns the agent's fogged view (the 22 input planes of `features.py`) into a latent.
- A **predictor** takes that latent and a candidate move, and predicts the latent of the position
  after the move.
- During training, a **target encoder** (a slowly updated copy of the encoder) encodes the
  **full real board** after the move, and the predictor learns to match it. This target is used
  only in training; the agent never sees the real board at play time.
- A **scoring head** scores each predicted latent. It is trained so that the move full-board
  Stockfish chose scores highest among all legal moves. At play time the agent predicts a latent
  for every legal move and plays the highest score.

## Files

| File | What it does |
|---|---|
| `generate_data.py` | Plays and labels exactly the same games and positions as `baselines/imitation/generate_data.py` (same `--games`, `--workers`, `--seed`), and adds, for 4 candidate moves per position (the teacher move plus 3 random legal moves), the full real board after the move. |
| `train.py` | Trains `agents/jepa/model.py` with the move loss plus `--jepa-weight` times the JEPA loss (0 switches the JEPA loss off, for the controlled comparison), and saves the weights and `config.json` into `--agent-dir`. |
| `../agents/jepa/model.py` | The networks: `Encoder`, `Predictor`, `JepaNet` (encoder + predictor + scoring head). |
| `../agents/jepa/agent.py` | The agent: predicts and scores the latent after every legal move, plays the best. |
| `../agents/jepa/features.py` | Unchanged copy of the baseline's input encoding. |

Example:

    python jepa/generate_data.py --games 16000 --workers 8 --out data/jepa16k --seed 0
    cp -r agents/jepa runs/agent_jepa
    python jepa/train.py --data data/jepa16k --agent-dir runs/agent_jepa --epochs 8 --seed 0

Tests: `tests/test_jepa_data.py`, `tests/test_jepa_model.py`.
## JEPA v2: uncover the hidden board

v1 never directly tried to see the hidden pieces. v2 does:

1. **Encoder:** fogged planes -> latent map, 16 numbers per square.
2. **Uncover now:** refines the map into a guess of the whole board, hidden squares included.
3. **Predictor (uncover after):** board map + one move (from/to planes) -> the board after that
   move, for every legal move.
4. **Score head:** scores each after-board; the agent plays the best one.

Files: `agents/jepa2/` (model, agent, features), `jepa/train2.py`, `tests/test_jepa2.py`.
397,590 parameters.

Training loss = move loss (teacher move must score highest among all legal moves) + an uncover
loss on squares hidden from the player only (not visible, no own piece), for the board now and
after each of the K=4 stored candidate moves. Three arms, chosen with `--aux`:

| `--aux` | Uncover loss |
|---|---|
| `jepa` | per-square MSE to an EMA target encoder's map of the real board (layer-normalized per square, no gradient) |
| `pieces` | per-square cross-entropy to the real piece (0 empty, 1..12) |
| `none` | none (control) |

Needs the `full_x` and `next_x` arrays from `jepa/generate_data.py`. Example (about 30 minutes
per arm on an Apple GPU, about 7 hours on CPU):

    cp -r agents/jepa2 runs/agent_v2_jepa
    python jepa/train2.py --data data/jepa2_16k --agent-dir runs/agent_v2_jepa --aux jepa --device mps
