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