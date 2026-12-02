"""Is the value head move-aware? Compare how each model's predicted value varies across the candidate
moves of a position with Stockfish's labels, on positions no model trained on.

    python jepa/value_spread.py --data data/fresh_r2 runs/agent_plan1_jepa_r2 runs/agent_plan1_none_r2

For each model:
  pair accuracy      teacher move vs a random candidate, when Stockfish's values differ by more than 0.05
  within corr        per-position correlation between predicted and true values of the 4 candidates
  spread pred/true   average spread (std) of the 4 candidates' values, predicted vs true
  after-move change  average distance between the model's board maps after different candidate moves,
                     relative to the size of its board map (how much the move changes its board)
  value error        mean absolute error of the predicted value
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file

_spec = importlib.util.spec_from_file_location(
    "jepa_train_plan", os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_plan.py"))
tp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tp)
KEYS = ("in_planes", "channels", "blocks", "latent_channels", "plan_steps", "value_weight")


def load(agent_dir):
    cfg = json.load(open(os.path.join(agent_dir, "config.json")))
    net = tp.load_model_module(agent_dir).PlanNet(**{k: cfg[k] for k in KEYS})
    net.load_state_dict(load_file(os.path.join(agent_dir, "weights", "model.safetensors")))
    return net.eval(), cfg.get("cp_scale", 1000.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--max", type=int, default=20000)
    args = ap.parse_args()
    torch.set_num_threads(4)
    data = [np.load(s) for s in sorted(glob.glob(os.path.join(args.data, "*.npz")))]
    cat = lambda key: np.concatenate([d[key] for d in data])
    x, cand, cp, ok = cat("x"), cat("cand").astype(np.int64), cat("cp").astype(np.float32), cat("value_ok")
    keep = ok.all(1) & np.array([len(set(c)) == len(c) for c in cand])
    x, cand, cp = x[keep][:args.max], cand[keep][:args.max], cp[keep][:args.max]
    print(f"{len(cand)} positions with 4 different candidates and valid labels")
    for agent_dir in args.agents:
        net, scale = load(agent_dir)
        vt = tp.cp_to_value(cp, scale)
        preds, changes = [], []
        with torch.no_grad():
            for i in range(0, len(cand), 512):
                board = net.board(torch.from_numpy(x[i:i + 512]).float())
                after = net.after(board, torch.from_numpy(cand[i:i + 512]))            # [B, K, D, 8, 8]
                preds.append(torch.sigmoid(net.value_logit(net.judged(after))).numpy())
                k = after.shape[1]
                dist = (after[:, :, None] - after[:, None]).flatten(3).norm(dim=3)    # [B, K, K]
                changes.append((dist.sum((1, 2)) / (k * (k - 1)) / board.flatten(1).norm(dim=1)).numpy())
        p, ch = np.concatenate(preds), np.concatenate(changes)
        pd, td = p[:, :1] - p[:, 1:], vt[:, :1] - vt[:, 1:]
        pair = ((pd > 0) == (td > 0))[np.abs(td) > 0.05].mean()
        pc, tc = p - p.mean(1, keepdims=True), vt - vt.mean(1, keepdims=True)
        denom = np.sqrt((pc ** 2).sum(1) * (tc ** 2).sum(1))
        good = denom > 1e-9
        corr = ((pc * tc).sum(1)[good] / denom[good]).mean()
        print(f"{os.path.basename(agent_dir):26s} pair {pair:.3f}  within corr {corr:.3f}  "
              f"spread pred {p.std(1).mean():.3f} / true {vt.std(1).mean():.3f}  "
              f"after-move change {ch.mean():.3f}  value error {np.abs(p - vt).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
