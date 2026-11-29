"""Measure how well each JEPA v2 arm uncovered the hidden board.

    python jepa/probe2.py --data data/jepa2_16k runs/agent_v2_jepa runs/agent_v2_pieces runs/agent_v2_none

Uses the validation positions the models never trained on (same split as jepa/train2.py).
For each model, a linear probe (1x1 conv, 16 -> 13 piece classes) is fit on the "uncover now"
map of half of those positions and tested on the other half, on hidden squares only (not visible,
no own piece). Also reports the pieces arm's own piece head, and two references: always "empty",
and "the enemy piece last seen there, else empty" (from the memory planes the model gets as input).
Scores: accuracy on all hidden squares, and on hidden squares that hold an enemy piece.
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

_spec = importlib.util.spec_from_file_location(
    "jepa_train_v2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "train2.py"))
train2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train2)

SIZE_KEYS = ("in_planes", "channels", "blocks", "latent_channels")


def load_net(agent_dir):
    cfg = json.load(open(os.path.join(agent_dir, "config.json")))
    net = train2.load_model_module(agent_dir).JepaNet2(**{k: cfg[k] for k in SIZE_KEYS})
    net.load_state_dict(load_file(os.path.join(agent_dir, "weights", "model.safetensors")))
    return net.eval(), cfg.get("aux")


def scores(pred, labels, hidden):
    """Accuracy on hidden squares, and on hidden squares that hold an enemy piece."""
    occupied = hidden & (labels > 0)
    return ((pred[hidden] == labels[hidden]).float().mean().item(),
            (pred[occupied] == labels[occupied]).float().mean().item())


def memory_guess(x):
    """Enemy piece last seen on each square (memory planes 13..18 -> labels 7..12), else empty."""
    mem = x[:, 13:19]
    return torch.where(mem.sum(1) > 0, mem.argmax(1) + 7, torch.zeros_like(mem.argmax(1)))


def fit_probe(feats, labels, hidden, steps=300, lr=0.01):
    torch.manual_seed(0)
    probe = nn.Conv2d(feats.shape[1], 13, 1)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    for _ in range(steps):
        loss = train2.masked_mean(F.cross_entropy(probe(feats), labels, reduction="none"), hidden)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--data", default="data/jepa2_16k")
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = [np.load(s) for s in sorted(glob.glob(os.path.join(args.data, "*.npz")))]
    x = np.concatenate([d["x"] for d in data])
    full_x = np.concatenate([d["full_x"] for d in data])
    n, n_planes = len(x), x.shape[1]
    np.random.seed(args.seed)
    perm = np.random.permutation(n)
    n_val = max(1, int(args.val * n))
    val_idx = np.sort(perm[:n_val])

    xv = torch.from_numpy(x[val_idx]).float()
    fullv = torch.from_numpy(np.unpackbits(full_x[val_idx], axis=1).reshape(n_val, n_planes, 8, 8)).float()
    hidden = train2.hidden_squares(xv)
    labels = train2.piece_labels(fullv)
    half = n_val // 2
    fit, test = slice(0, half), slice(half, None)
    h, lab = hidden[test], labels[test]
    print(f"{n_val} validation positions ({n_val - half} tested); hidden squares tested: {int(h.sum())}, "
          f"holding an enemy piece: {int((h & (lab > 0)).sum())}")
    print(f"{'':34s} {'all hidden':>11s} {'enemy piece':>12s}")

    def row(name, pred):
        a, e = scores(pred, lab, h)
        print(f"{name:34s} {a:11.3f} {e:12.3f}", flush=True)

    row("reference: always empty", torch.zeros_like(lab))
    row("reference: last seen, else empty", memory_guess(xv[test]))
    for agent_dir in args.agents:
        net, aux = load_net(agent_dir)
        with torch.no_grad():
            maps = torch.cat([net.board(xv[i:i + 1024]) for i in range(0, n_val, 1024)])
        probe = fit_probe(maps[fit], labels[fit], hidden[fit])
        with torch.no_grad():
            row(f"{os.path.basename(agent_dir)}: linear probe", probe(maps[test]).argmax(1))
            if aux == "pieces":
                row(f"{os.path.basename(agent_dir)}: own piece head", net.piece_head(maps[test]).argmax(1))


if __name__ == "__main__":
    main()
