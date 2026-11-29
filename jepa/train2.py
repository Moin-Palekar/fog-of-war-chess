"""Train JEPA v2 (agents/jepa2/model.py) on data from jepa/generate_data.py.

    python jepa/train2.py --data data/jepa2_16k --agent-dir runs/agent_v2_jepa --aux jepa
    python jepa/train2.py --data data/jepa2_16k --agent-dir runs/agent_v2_pieces --aux pieces
    python jepa/train2.py --data data/jepa2_16k --agent-dir runs/agent_v2_none --aux none

Loss = move loss + aux_weight * uncover loss
  move loss     cross-entropy over ALL legal moves of score(after(board, move)); the teacher
                (full-board Stockfish) move must score highest
  uncover loss  only on squares hidden from us now (not visible, no own piece), for the board
                now (vs the full real board) and after each of the K stored candidate moves
                (vs the full real board after that move)
    jepa    per-square MSE to the EMA target encoder's map of the full real board
            (layer-normalized per square, no gradient)
    pieces  per-square cross-entropy to the real piece (0 empty, 1..12)
    none    no uncover loss (control)
The target encoder is used only in training and is not saved.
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

_spec = importlib.util.spec_from_file_location(
    "jepa_train_v1", os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py"))
_v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v1)
load_model_module = _v1.load_model_module
legal_lists = _v1.legal_lists
teacher_positions = _v1.teacher_positions
ema_update = _v1.ema_update


def hidden_squares(x):
    """[B, 22, 8, 8] fogged planes -> [B, 8, 8] True where the square is not visible and has no own piece."""
    return (x[:, 12] == 0) & (x[:, :6].sum(1) == 0)


def piece_labels(planes):
    """Full planes [B, 22, 8, 8] -> [B, 8, 8] labels: 0 empty, 1..12 = piece plane index + 1."""
    pieces = planes[:, :12]
    return (pieces.argmax(1) + 1) * (pieces.sum(1) > 0).long()


def norm_map(m):
    """Layer-normalize a [B, D, 8, 8] map over D, separately for each square."""
    return F.layer_norm(m.permute(0, 2, 3, 1), m.shape[1:2]).permute(0, 3, 1, 2)


def masked_mean(values, mask):
    mask = mask.float()
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def uncover_loss(net, target_encoder, aux, pred, true_planes, hidden):
    """pred [N, D, 8, 8] uncovered map, true_planes [N, 22, 8, 8] full real board, hidden [N, 8, 8]."""
    if aux == "jepa":
        with torch.no_grad():
            tgt = norm_map(target_encoder(true_planes))
        per_square = ((pred - tgt) ** 2).mean(1)
    else:
        per_square = F.cross_entropy(net.piece_head(pred), piece_labels(true_planes), reduction="none")
    return masked_mean(per_square, hidden)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/jepa2_16k")
    ap.add_argument("--agent-dir", default="runs/agent_v2_jepa")
    ap.add_argument("--aux", choices=["jepa", "pieces", "none"], default="jepa")
    ap.add_argument("--aux-weight", type=float, default=1.0)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--latent-channels", type=int, default=16)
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
    full_x = np.concatenate([d["full_x"] for d in data])
    cand = np.concatenate([d["cand"] for d in data]).astype(np.int64)
    next_x = np.concatenate([d["next_x"] for d in data])
    n, n_planes, k = len(y), x.shape[1], cand.shape[1]
    perm = np.random.permutation(n)
    n_val = max(1, int(args.val * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    print(f"{n} positions from {len(shards)} shards; {len(tr_idx)} train / {n_val} validation; "
          f"aux {args.aux} weight {args.aux_weight}", flush=True)

    dev = torch.device(args.device)
    net = load_model_module(args.agent_dir).JepaNet2(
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
        full = np.unpackbits(full_x[idx], axis=1).reshape(len(idx), n_planes, 8, 8)
        nxt = np.unpackbits(next_x[idx], axis=2).reshape(len(idx) * k, n_planes, 8, 8)
        return (torch.from_numpy(x[idx]).float().to(dev), moves.to(dev), valid.to(dev),
                teacher_positions(moves, valid, yb).to(dev), torch.from_numpy(cand[idx]).to(dev),
                torch.from_numpy(full).float().to(dev), torch.from_numpy(nxt).float().to(dev))

    def scores_of(board, moves, valid):
        return net.score(net.after(board, moves)).masked_fill(~valid, -1e9)

    for ep in range(args.epochs):
        net.train()
        t = time.time()
        np.random.shuffle(tr_idx)
        tot_move, tot_aux = 0.0, 0.0
        for i in range(0, len(tr_idx), args.batch):
            idx = tr_idx[i:i + args.batch]
            xb, moves, valid, target, candb, fullb, nextb = batch(idx)
            board = net.board(xb)
            loss_move = F.cross_entropy(scores_of(board, moves, valid), target)
            loss = loss_move
            if args.aux != "none":
                hidden = hidden_squares(xb)
                after_c = net.after(board, candb).flatten(0, 1)            # [B * K, D, 8, 8]
                loss_aux = 0.5 * (
                    uncover_loss(net, target_encoder, args.aux, board, fullb, hidden)
                    + uncover_loss(net, target_encoder, args.aux, after_c, nextb,
                                   hidden.repeat_interleave(k, 0)))
                loss = loss + args.aux_weight * loss_aux
                tot_aux += loss_aux.item() * len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if args.aux == "jepa":
                ema_update(target_encoder, net.encoder, args.ema)
            tot_move += loss_move.item() * len(idx)
        net.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, n_val, 1024):
                xb, moves, valid, target, _, _, _ = batch(val_idx[i:i + 1024])
                correct += (scores_of(net.board(xb), moves, valid).argmax(1) == target).sum().item()
        print(f"epoch {ep + 1}: move loss {tot_move / len(tr_idx):.3f}, uncover loss {tot_aux / len(tr_idx):.4f}, "
              f"validation match with teacher {correct / n_val:.3f} ({time.time() - t:.0f}s)", flush=True)

    os.makedirs(os.path.join(args.agent_dir, "weights"), exist_ok=True)
    save_file({name: v.detach().cpu().contiguous() for name, v in net.state_dict().items()},
              os.path.join(args.agent_dir, "weights", "model.safetensors"))
    json.dump({"in_planes": n_planes, "channels": args.channels, "blocks": args.blocks,
               "latent_channels": args.latent_channels, "aux": args.aux},
              open(os.path.join(args.agent_dir, "config.json"), "w"), indent=1)
    print(f"saved to {args.agent_dir}/weights/model.safetensors")


if __name__ == "__main__":
    main()
