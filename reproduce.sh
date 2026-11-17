#!/usr/bin/env bash
# Reproduce submission/ end to end, from a fresh clone. The staff run this file to replicate
# my entry (docs/POLICIES.md), so keep it working and keep REPRODUCE.md in sync with it.
#
# It reproduces the entry trained on 16,000 games: about 20 minutes of data generation on
# 8 CPU workers and about 25 minutes of training on CPU (measured on a MacBook Air; faster
# with a GPU). The number of workers is fixed at 8 because the generated data depends on it.
#
#   bash reproduce.sh                 # uses $STOCKFISH and $DEVICE (cpu or cuda)
set -euo pipefail
WORKERS=8
DEVICE=${DEVICE:-$(python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")}
: "${STOCKFISH:?set STOCKFISH to your Stockfish binary (bash scripts/get_stockfish.sh)}"

echo "== 1. data: 16,000 games between reference bots, labelled by full-board Stockfish"
python baselines/imitation/generate_data.py --games 16000 --workers "$WORKERS" --out data/g16k --seed 0

echo "== 2. training: 8 epochs into submission/"
python baselines/imitation/train.py --data data/g16k --agent-dir submission --epochs 8 --seed 0 --device "$DEVICE"

echo "== 3. checks"
python -m fow.validate submission --device "$DEVICE"
sha256sum submission/weights/*.safetensors