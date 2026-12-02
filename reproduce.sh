#!/usr/bin/env bash
# Reproduce submission/ end to end, from a fresh clone. The staff run this file to replicate
# my entry (docs/POLICIES.md), so keep it working and keep REPRODUCE.md in sync with it.
#
# The entry is plan1-jepa-r2 (agents/plan, 96 channels, 806,466 parameters), built in three stages:
#   1. data: 16,000 games between reference bots, full-board Stockfish teacher labels plus planning
#      labels (value and best reply for 4 candidate moves, from a second engine). About 62 min on
#      8 CPU workers (MacBook Air). Workers fixed at 8 because the data depends on it.
#   2. first model (entry-3's plan1-jepa, 64 channels) into runs/repro_stage1/ (about 30 min, Apple GPU);
#      DAgger round 1: it plays 8,000 games against bot:guess-sf-32x4000 (about 3.5 hours, CPU).
#   3. second model (96 channels) on both data sets into runs/repro_stage2/ (about 70 min, GPU);
#      DAgger round 2: it plays 10,000 games with 4 random opening moves, half against itself and half
#      against guess-sf 16x1000, 32x4000, 64x2000 and 8x16000 (about 2.8 hours, CPU).
#   4. final model (96 channels) on all three data sets into submission/ (about 1.5 hours, GPU).
# In total about 9.7 hours on a MacBook Air; on CPU only, training takes much longer.
# On the MacBook Air each stage should rebuild byte-identically (the final weights match the entry,
# e7fde346...). On other GPUs training may not be bit-identical; then check the rebuild by rating it
# against the reference bots. It should land within 100 Elo of the entry (about 1440 with this
# command; the Stockfish-based bots are not exactly repeatable between runs):
#   python -m fow.arena submission bot:greedy bot:guess-sf-4x500 bot:guess-sf-16x1000 --games 1000 --workers 8 --seed 2
#
#   bash reproduce.sh                 # uses $STOCKFISH and $DEVICE (mps, cuda or cpu; auto if unset)
set -euo pipefail
WORKERS=8
DEVICE=${DEVICE:-$(python -c "import torch; print('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')")}
: "${STOCKFISH:?set STOCKFISH to your Stockfish binary (bash scripts/get_stockfish.sh)}"
sha() { if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
new_agent() { rm -rf "$1" && mkdir -p "$1" && cp agents/plan/agent.py agents/plan/features.py agents/plan/model.py "$1"/; }
echo "device: $DEVICE"

echo "== 1. data: 16,000 games, teacher labels plus planning labels (value and reply)"
python jepa/generate_data.py --games 16000 --workers "$WORKERS" --out data/plan16k --seed 0 --plan-nodes 2000

echo "== 2a. first model (entry-3's plan1-jepa) into runs/repro_stage1/"
new_agent runs/repro_stage1
python jepa/train_plan.py --data data/plan16k --agent-dir runs/repro_stage1 --plan-steps 1 --aux jepa --epochs 8 --seed 0 --device "$DEVICE"
sha runs/repro_stage1/weights/model.safetensors

echo "== 2b. DAgger round 1: the first model plays 8,000 games against bot:guess-sf-32x4000"
python jepa/generate_data.py --games 8000 --workers "$WORKERS" --out data/dagger32 --seed 1 --plan-nodes 2000 --agent runs/repro_stage1 --opponent bot:guess-sf-32x4000 --keep 1.0
rm -rf data/plan_dagger && mkdir -p data/plan_dagger
ln -s "$PWD"/data/plan16k/*.npz "$PWD"/data/dagger32/*.npz data/plan_dagger/

echo "== 3a. second model (96 channels) on both data sets into runs/repro_stage2/"
new_agent runs/repro_stage2
python jepa/train_plan.py --data data/plan_dagger --agent-dir runs/repro_stage2 --plan-steps 1 --aux jepa --channels 96 --epochs 8 --seed 0 --device "$DEVICE"
sha runs/repro_stage2/weights/model.safetensors

echo "== 3b. DAgger round 2: the second model plays 10,000 games (half self-play, half four stronger bots)"
python jepa/generate_data.py --games 10000 --workers "$WORKERS" --out data/r2 --seed 2 --plan-nodes 2000 --agent runs/repro_stage2 --opponent self,self,self,self,bot:guess-sf-16x1000,bot:guess-sf-32x4000,bot:guess-sf-64x2000,bot:guess-sf-8x16000 --random-plies 4 --keep 1.0
rm -rf data/plan_r2 && mkdir -p data/plan_r2
ln -s "$PWD"/data/plan16k/*.npz "$PWD"/data/dagger32/*.npz "$PWD"/data/r2/*.npz data/plan_r2/

echo "== 4. final model (96 channels) on all three data sets into submission/"
python jepa/train_plan.py --data data/plan_r2 --agent-dir submission --plan-steps 1 --aux jepa --channels 96 --epochs 8 --seed 0 --device "$DEVICE"

echo "== 5. checks"
python -m fow.validate submission --device cpu
sha submission/weights/*.safetensors
