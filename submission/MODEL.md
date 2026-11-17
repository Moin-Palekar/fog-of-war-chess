# Model card: imitation CNN trained on 16,000 games

- **Name:** imitation policy (residual CNN, no search), trained on 16,000 games
- **Tournament device:** cpu
- **Core model:** `model.py` `PolicyNet(in_planes=22, channels=64, blocks=4)`; scores every (from, to) square pair. Same code as the course baseline; only the weights differ.
- **Parameters:** 314,057 as counted by `python -m fow.params submission` (312,896 trainable weights plus batch-norm statistics stored in the file)
- **Weight files and SHA-256:** `weights/model.safetensors`, `6f722bef109f872a7231eaec995a38189c90f450fe6630e298277e9102f73afe`
- **Input:** 22 planes; see `features.py`
- **Training data:** 323,310 positions from 16,000 games between reference bots, each labelled with full-board Stockfish 19 at 5,000 nodes (`baselines/imitation/generate_data.py --games 16000 --workers 8 --seed 0`). The exact data depends on `--workers 8`.
- **Training:** `baselines/imitation/train.py --epochs 8 --seed 0 --device cpu` (AdamW, one-cycle learning rate 2e-3, batch 256)
- **Training compute:** MacBook Air (Apple Silicon), CPU only, no GPU. Data generation 19 min 23 s on 8 workers (about 2.6 CPU core-hours); training about 24 minutes (8 epochs at about 183 s).
- **Validation match with teacher:** 40.2% of held-out positions (top move equals the teacher's)
- **Local rating:** 1326, 95% interval [1261, 1388], from 200 games against bot:greedy and bot:guess-sf-4x500 (see JOURNAL.md, 2026-11-17)
- **How to reproduce:** `bash reproduce.sh` (see `REPRODUCE.md`)