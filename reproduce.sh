#!/usr/bin/env bash
# Reproduce submission/ end to end, from a fresh clone. The staff run this file to replicate
# my entry (docs/POLICIES.md), so keep it working and keep REPRODUCE.md in sync with it.
#
# The entry is the planning agent plan1-jepa (agents/plan, 430,402 parameters):
#   1. data: 16,000 games between reference bots, labelled by full-board Stockfish, plus a
#      Stockfish value and best reply for 4 candidate moves per position (a second engine, so
#      the teacher labels are identical to the course generator's). About 60 minutes on 8 CPU
#      workers (MacBook Air). The number of workers is fixed at 8 because the data depends on it.
#   2. training: 8 epochs into submission/. About 30 minutes on an Apple GPU (mps); a CUDA GPU
#      should be similar or faster; on CPU expect several hours.
# On the MacBook Air that trained the entry, a fresh-clone run rebuilt the weights byte-identically
# (70 minutes). On other GPUs training may not be bit-identical; then check a rebuild by rating it
# against the reference bots; it should land within 100 Elo of the submitted agent (1320 to 1340
# with this command, seed 1; the Stockfish-based bots are not exactly repeatable between runs):
#   python -m fow.arena submission bot:greedy bot:guess-sf-4x500 bot:guess-sf-16x1000 --games 1000 --workers 8 --seed 1
#
#   bash reproduce.sh                 # uses $STOCKFISH and $DEVICE (mps, cuda or cpu; auto if unset)
set -euo pipefail
WORKERS=8
DEVICE=${DEVICE:-$(python -c "import torch; print('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')")}
: "${STOCKFISH:?set STOCKFISH to your Stockfish binary (bash scripts/get_stockfish.sh)}"
echo "device: $DEVICE"

echo "== 1. data: 16,000 games, teacher labels plus planning labels (value and reply)"
python jepa/generate_data.py --games 16000 --workers "$WORKERS" --out data/plan16k --seed 0 --plan-nodes 2000

echo "== 2. training: plan1-jepa, 8 epochs into submission/"
python jepa/train_plan.py --data data/plan16k --agent-dir submission --plan-steps 1 --aux jepa \
    --epochs 8 --seed 0 --device "$DEVICE"

echo "== 3. checks"
python -m fow.validate submission --device cpu
if command -v sha256sum > /dev/null; then sha256sum submission/weights/*.safetensors; else shasum -a 256 submission/weights/*.safetensors; fi
