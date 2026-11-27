"""Train the JEPA agent (agents/jepa/model.py) on data from jepa/generate_data.py.

    python jepa/train.py --data data/jepa16k --agent-dir runs/agent_jepa --epochs 8 --seed 0
    python jepa/train.py --data data/jepa16k --agent-dir runs/agent_nojepa --jepa-weight 0 --epochs 8 --seed 0

Loss = move loss + jepa_weight * JEPA loss
  move loss  cross-entropy: among ALL legal moves, the teacher (full-board Stockfish) move must
             score highest
  JEPA loss  for each stored candidate move, the predicted latent must match the target encoder's
             latent of the full real board after the move (layer-normalized, no gradient)
The target encoder is an exponential moving average (EMA) of the encoder. It is used only here;
only the encoder, predictor and scoring head are saved to <agent-dir>/weights/model.safetensors.
"""
import argparse
import copy
import glob
import importlib.util
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file


def load_model_module(agent_dir):
    spec = importlib.util.spec_from_file_location("jepa_model", os.path.join(agent_dir, "model.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def legal_lists(packed):
    """Packed legal masks [B, 512] -> legal move indices [B, L] padded to the longest list,
    and a mask [B, L] that is True for real moves and False for padding."""
    bits = torch.from_numpy(np.unpackbits(packed, axis=1)).long()        # [B, 4096]
    counts = bits.sum(1)
    longest = int(counts.max())
    moves = torch.argsort(bits, dim=1, descending=True, stable=True)[:, :longest]
    valid = torch.arange(longest)[None, :] < counts[:, None]
    return moves, valid


def teacher_positions(moves, valid, y):
    """Where the teacher move sits in each row of `moves`."""
    return ((moves == y[:, None]) & valid).long().argmax(1)


def move_loss(net, z, moves, valid, target):
    scores = net.score(net.predict(z, moves)).masked_fill(~valid, -1e9)
    return F.cross_entropy(scores, target), scores


def jepa_loss(net, target_encoder, z, cand, next_planes):
    """Predicted latents for the candidate moves vs the target encoder's latents of the boards
    after them. next_planes: [B * K, planes, 8, 8]."""
    pred = net.predict(z, cand)                                         # [B, K, D]
    with torch.no_grad():
        tgt = target_encoder(next_planes).view(pred.shape)
        tgt = F.layer_norm(tgt, tgt.shape[-1:])
    return F.mse_loss(pred, tgt)


@torch.no_grad()
def ema_update(target_encoder, encoder, decay):
    for t, o in zip(target_encoder.parameters(), encoder.parameters()):
        t.mul_(decay).add_(o, alpha=1 - decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/jepa16k")
    ap.add_argument("--agent-dir", default="runs/agent_jepa")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--latent-channels", type=int, default=8)
    ap.add_argument("--jepa-weight", type=float, default=1.0, help="0 switches the JEPA loss off")
    ap.add_argument("--ema", type=float, default=0.996, help="target encoder moving-average decay")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    shards = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    data = [np.load(s) for s in shards]
    x = np.concatenate([d["x"] for d in data])
    y = np.concatenate([d["y"] for d in data]).astype(np.int64)
    legal = np.concatenate([d["legal"] for d in data])
    cand = np.concatenate([d["cand"] for d in data]).astype(np.int64)
    next_x = np.concatenate([d["next_x"] for d in data])
    n, n_planes, k = len(y), x.shape[1], cand.shape[1]
    perm = np.random.permutation(n)
    n_val = max(1, int(args.val * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    print(f"{n} positions from {len(shards)} shards; {len(tr_idx)} train / {n_val} validation; "
          f"jepa weight {args.jepa_weight}", flush=True)

    dev = torch.device(args.device)
    net = load_model_module(args.agent_dir).JepaNet(
        n_planes, args.channels, args.blocks, args.latent_channels).to(dev)
    target_encoder = copy.deepcopy(net.encoder)
    for p in target_encoder.parameters():
        p.requires_grad_(False)
    print(f"model: {sum(p.numel() for p in net.parameters()):,} parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(tr_idx) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    def batch(idx):
        moves, valid = legal_lists(legal[idx])
        yb = torch.from_numpy(y[idx])
        planes = np.unpackbits(next_x[idx], axis=2).reshape(len(idx) * k, n_planes, 8, 8)
        return (torch.from_numpy(x[idx]).float().to(dev), moves.to(dev), valid.to(dev),
                teacher_positions(moves, valid, yb).to(dev), torch.from_numpy(cand[idx]).to(dev),
                torch.from_numpy(planes).float().to(dev))

    for ep in range(args.epochs):
        net.train()
        target_encoder.train()
        t = time.time()
        np.random.shuffle(tr_idx)
        tot_move, tot_jepa = 0.0, 0.0
        for i in range(0, len(tr_idx), args.batch):
            idx = tr_idx[i:i + args.batch]
            xb, moves, valid, target, candb, next_planes = batch(idx)
            z = net.encoder(xb)
            loss_move, _ = move_loss(net, z, moves, valid, target)
            loss = loss_move
            if args.jepa_weight > 0:
                loss_jepa = jepa_loss(net, target_encoder, z, candb, next_planes)
                loss = loss + args.jepa_weight * loss_jepa
                tot_jepa += loss_jepa.item() * len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if args.jepa_weight > 0:
                ema_update(target_encoder, net.encoder, args.ema)
            tot_move += loss_move.item() * len(idx)
        net.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, n_val, 1024):
                xb, moves, valid, target, _, _ = batch(val_idx[i:i + 1024])
                _, scores = move_loss(net, net.encoder(xb), moves, valid, target)
                correct += (scores.argmax(1) == target).sum().item()
        print(f"epoch {ep + 1}: move loss {tot_move / len(tr_idx):.3f}, jepa loss {tot_jepa / len(tr_idx):.4f}, "
              f"validation match with teacher {correct / n_val:.3f} ({time.time() - t:.0f}s)", flush=True)

    os.makedirs(os.path.join(args.agent_dir, "weights"), exist_ok=True)
    save_file({name: v.detach().cpu().contiguous() for name, v in net.state_dict().items()},
              os.path.join(args.agent_dir, "weights", "model.safetensors"))
    json.dump({"in_planes": n_planes, "channels": args.channels, "blocks": args.blocks,
               "latent_channels": args.latent_channels},
              open(os.path.join(args.agent_dir, "config.json"), "w"), indent=1)
    print(f"saved to {args.agent_dir}/weights/model.safetensors")


if __name__ == "__main__":
    main()