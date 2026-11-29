"""Train the planning agent (agents/plan/model.py) on data from jepa/generate_data.py --plan-nodes.

    python jepa/train_plan.py --data data/plan16k --agent-dir runs/agent_plan2_jepa --plan-steps 2 --aux jepa --device mps
    python jepa/train_plan.py --data data/plan16k --agent-dir runs/agent_plan2_none --plan-steps 2 --aux none --device mps
    python jepa/train_plan.py --data data/plan16k --agent-dir runs/agent_plan1_jepa --plan-steps 1 --aux jepa --device mps

Loss = move loss + value_loss_weight * value loss + aux_weight * uncover loss
  move loss     as jepa/train2.py: the teacher move must have the highest policy score among all
                legal moves
  value loss    for each of the K stored candidate moves: soft cross-entropy between the value head
                (judging the board after the predicted reply, or right after my move with
                --plan-steps 1) and Stockfish's evaluation of the real board after the move,
                converted with 1 / (1 + 10 ** (-cp / cp_scale)); invalid labels are skipped
  uncover loss  (--aux jepa) per-square MSE on hidden squares to the EMA target encoder's map of
                the real board: now, after each candidate, and (2 steps) after Stockfish's reply
Validation prints: policy-only and policy+value match with the teacher, value error, and pair
accuracy (when Stockfish rates the teacher move clearly above a random candidate, how often the
value head agrees).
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
    "jepa_train_v2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "train2.py"))
_t2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_t2)
load_model_module, legal_lists, teacher_positions = _t2.load_model_module, _t2.legal_lists, _t2.teacher_positions
ema_update, hidden_squares, uncover_loss, masked_mean = _t2.ema_update, _t2.hidden_squares, _t2.uncover_loss, _t2.masked_mean


def cp_to_value(cp, scale):
    return 1.0 / (1.0 + 10.0 ** (-cp / scale))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/plan16k")
    ap.add_argument("--agent-dir", default="runs/agent_plan2_jepa")
    ap.add_argument("--plan-steps", type=int, choices=[1, 2], default=2)
    ap.add_argument("--aux", choices=["jepa", "none"], default="jepa")
    ap.add_argument("--aux-weight", type=float, default=1.0)
    ap.add_argument("--value-loss-weight", type=float, default=1.0)
    ap.add_argument("--value-weight", type=float, default=5.0, help="move score = log policy + this * value")
    ap.add_argument("--cp-scale", type=float, default=1000.0)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--latent-channels", type=int, default=16)
    ap.add_argument("--ema", type=float, default=0.996)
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
    cat = lambda key: np.concatenate([d[key] for d in data])
    x, y, legal, full_x = cat("x"), cat("y").astype(np.int64), cat("legal"), cat("full_x")
    cand, next_x, reply_x = cat("cand").astype(np.int64), cat("next_x"), cat("reply_x")
    vtarget = cp_to_value(cat("cp").astype(np.float32), args.cp_scale).astype(np.float32)
    vok = cat("value_ok")
    n, n_planes, k = len(y), x.shape[1], cand.shape[1]
    perm = np.random.permutation(n)
    n_val = max(1, int(args.val * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    print(f"{n} positions from {len(shards)} shards; {len(tr_idx)} train / {n_val} validation; "
          f"plan steps {args.plan_steps}, aux {args.aux}, valid value labels {vok.mean():.4f}", flush=True)

    dev = torch.device(args.device)
    net = load_model_module(args.agent_dir).PlanNet(
        n_planes, args.channels, args.blocks, args.latent_channels, args.plan_steps, args.value_weight).to(dev)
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
        unpack = lambda a, shape: torch.from_numpy(np.unpackbits(a, axis=-1).reshape(shape)).float().to(dev)
        return dict(
            x=torch.from_numpy(x[idx]).float().to(dev), moves=moves.to(dev), valid=valid.to(dev),
            target=teacher_positions(moves, valid, yb).to(dev), cand=torch.from_numpy(cand[idx]).to(dev),
            full=unpack(full_x[idx], (len(idx), n_planes, 8, 8)),
            next=unpack(next_x[idx], (len(idx) * k, n_planes, 8, 8)),
            reply=unpack(reply_x[idx], (len(idx) * k, n_planes, 8, 8)),
            vt=torch.from_numpy(vtarget[idx]).to(dev), vok=torch.from_numpy(vok[idx]).to(dev))

    for ep in range(args.epochs):
        net.train()
        t = time.time()
        np.random.shuffle(tr_idx)
        tot = {"move": 0.0, "value": 0.0, "aux": 0.0}
        for i in range(0, len(tr_idx), args.batch):
            idx = tr_idx[i:i + args.batch]
            b = batch(idx)
            board = net.board(b["x"])
            policy = net.policy(net.after(board, b["moves"])).masked_fill(~b["valid"], -1e9)
            loss_move = F.cross_entropy(policy, b["target"])
            after_c = net.after(board, b["cand"])                          # [B, K, D, 8, 8]
            judged_c = net.judged(after_c)
            loss_value = masked_mean(F.binary_cross_entropy_with_logits(
                net.value_logit(judged_c), b["vt"], reduction="none"), b["vok"])
            loss = loss_move + args.value_loss_weight * loss_value
            if args.aux == "jepa":
                hidden = hidden_squares(b["x"])
                hk = hidden.repeat_interleave(k, 0)
                parts = [uncover_loss(net, target_encoder, "jepa", board, b["full"], hidden),
                         uncover_loss(net, target_encoder, "jepa", after_c.flatten(0, 1), b["next"], hk)]
                if args.plan_steps == 2:
                    parts.append(uncover_loss(net, target_encoder, "jepa", judged_c.flatten(0, 1), b["reply"], hk))
                loss_aux = sum(parts) / len(parts)
                loss = loss + args.aux_weight * loss_aux
                tot["aux"] += loss_aux.item() * len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if args.aux == "jepa":
                ema_update(target_encoder, net.encoder, args.ema)
            tot["move"] += loss_move.item() * len(idx)
            tot["value"] += loss_value.item() * len(idx)

        net.eval()
        pol_ok = comb_ok = 0
        err_sum = err_n = agree = pairs = 0.0
        with torch.no_grad():
            for i in range(0, n_val, 512):
                b = batch(val_idx[i:i + 512])
                board = net.board(b["x"])
                after_all = net.after(board, b["moves"])
                policy = net.policy(after_all).masked_fill(~b["valid"], -1e9)
                combined = net.combine(policy, net.value_logit(net.judged(after_all))).masked_fill(~b["valid"], -1e9)
                pol_ok += (policy.argmax(1) == b["target"]).sum().item()
                comb_ok += (combined.argmax(1) == b["target"]).sum().item()
                pred = torch.sigmoid(net.value_logit(net.judged(net.after(board, b["cand"]))))
                err_sum += ((pred - b["vt"]).abs() * b["vok"]).sum().item()
                err_n += b["vok"].sum().item()
                pd, td = pred[:, :1] - pred[:, 1:], b["vt"][:, :1] - b["vt"][:, 1:]
                okp = b["vok"][:, :1] & b["vok"][:, 1:] & (td.abs() > 0.05)
                agree += ((pd > 0) == (td > 0))[okp].sum().item()
                pairs += okp.sum().item()
        print(f"epoch {ep + 1}: move loss {tot['move'] / len(tr_idx):.3f}, value loss {tot['value'] / len(tr_idx):.4f}, "
              f"uncover loss {tot['aux'] / len(tr_idx):.4f} | validation: teacher match policy {pol_ok / n_val:.3f}, "
              f"policy+value {comb_ok / n_val:.3f}, value error {err_sum / max(err_n, 1):.3f}, "
              f"pair accuracy {agree / max(pairs, 1):.3f} ({time.time() - t:.0f}s)", flush=True)

    os.makedirs(os.path.join(args.agent_dir, "weights"), exist_ok=True)
    save_file({name: v.detach().cpu().contiguous() for name, v in net.state_dict().items()},
              os.path.join(args.agent_dir, "weights", "model.safetensors"))
    json.dump({"in_planes": n_planes, "channels": args.channels, "blocks": args.blocks,
               "latent_channels": args.latent_channels, "plan_steps": args.plan_steps,
               "value_weight": args.value_weight, "aux": args.aux, "cp_scale": args.cp_scale},
              open(os.path.join(args.agent_dir, "config.json"), "w"), indent=1)
    print(f"saved to {args.agent_dir}/weights/model.safetensors")


if __name__ == "__main__":
    main()
