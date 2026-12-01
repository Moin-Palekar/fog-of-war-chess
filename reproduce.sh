#!/usr/bin/env bash
# Reproduce submission/ end to end, from a fresh clone. The staff run this file to replicate
# my entry (docs/POLICIES.md), so keep it working and keep REPRODUCE.md in sync with it.
#
# The entry is plan1-jepa-dag (agents/plan, 430,402 parameters), built in two rounds:
#   1. data: 16,000 games between reference bots, full-board Stockfish teacher labels plus planning
#      labels (value and best reply for 4 candidate moves, from a second engine). About 62 min on
#      8 CPU workers (MacBook Air). Workers fixed at 8 because the data depends on it.
#   2. first model (entry-3's plan1-jepa) trained on that data into runs/repro_stage1/. About 30 min
#      on an Apple GPU (mps).
#   3. DAgger data: the first model plays 8,000 games against bot:guess-sf-32x4000 (rated about 1308);
#      every position it faces gets the same full-board labels, and its own move is played.
#      About 3.5 hours on 8 CPU workers.
#   4. final model trained on both data sets into submission/. About 45 min on an Apple GPU.
# In total about 5.3 hours on a MacBook Air; on CPU only, training takes several hours more.
# On the MacBook Air the first model rebuilt byte-identically (SHA-256 c00afb7e..., entry-3) and
# the final weights should match the entry (894285f0...). On other GPUs training may not be
# bit-identical; then check the rebuild by rating it against the reference bots. It should land
# within 100 Elo of the entry (about 1395 with this command; the Stockfish-based bots are not
# exactly repeatable between runs):
#   python -m fow.arena submission bot:greedy bot:guess-sf-4x500 bot:guess-sf-16x1000 --games 1000 --workers 8 --seed 1
#
#   bash reproduce.sh                 # uses $STOCKFISH and $DEVICE (mps, cuda or cpu; auto if unset)
set -euo pipefail
WORKERS=8
DEVICE=${DEVICE:-$(python -c "import torch; print('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')")}
: "${STOCKFISH:?set STOCKFISH to your Stockfish binary (bash scripts/get_stockfish.sh)}"
sha() { if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
echo "device: $DEVICE"

echo "== 1. data: 16,000 games, teacher labels plus planning labels (value and reply)"
python jepa/generate_data.py --games 16000 --workers "$WORKERS" --out data/plan16k --seed 0 --plan-nodes 2000

echo "== 2. first model (entry-3's plan1-jepa) into runs/repro_stage1/"
rm -rf runs/repro_stage1 && mkdir -p runs/repro_stage1
cp agents/plan/agent.py agents/plan/features.py agents/plan/model.py runs/repro_stage1/
python jepa/train_plan.py --data data/plan16k --agent-dir runs/repro_stage1 --plan-steps 1 --aux jepa --epochs 8 --seed 0 --device "$DEVICE"
sha runs/repro_stage1/weights/model.safetensors

echo "== 3. DAgger data: the first model plays 8,000 games against bot:guess-sf-32x4000"
python jepa/generate_data.py --games 8000 --workers "$WORKERS" --out data/dagger32 --seed 1 --plan-nodes 2000 --agent runs/repro_stage1 --opponent bot:guess-sf-32x4000 --keep 1.0

echo "== 4. final model on both data sets into submission/"
rm -rf data/plan_dagger && mkdir -p data/plan_dagger
ln -s "$PWD"/data/plan16k/*.npz "$PWD"/data/dagger32/*.npz data/plan_dagger/
python jepa/train_plan.py --data data/plan_dagger --agent-dir submission --plan-steps 1 --aux jepa --epochs 8 --seed 0 --device "$DEVICE"

echo "== 5. checks"
python -m fow.validate submission --device cpu
sha submission/weights/*.safetensors
