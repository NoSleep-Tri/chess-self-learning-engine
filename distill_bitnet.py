# -*- coding: utf-8 -*-
"""Train 1-bit (ternary BitNet b1.58, QAT) 10.9M-param chess net from Stockfish labels.

Architecture (Config):
  trunk 64ch x 5 residual blocks (warm-started from sf_distill_best.pt)
  policy head: 64 -> 4 (1x1) -> flatten 256 -> 2032 -> 4672  (ternary MLP)
  value head : 64 -> 16 (1x1) -> flatten 1024 -> 512 -> 1   (ternary MLP)
  total 10,928,601 params; all Conv/Linear weights ternary {-1,0,+1} * scale
  (per-output-channel absmean), trained with STE.

Loss = soft-CE(q_teacher, p_legal) + hard_weight * CE(best_move)
       + value_weight * MSE(value, target)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\lap\Desktop\chess")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

from chess_game import POLICY_SIZE
from config import Config
from network import ChessNet
from distill_sf import load_data, evaluate, fmt_metrics

SF_CKPT = r"C:\Users\lap\Desktop\chess\checkpoints\sf_distill_best.pt"


def build_config(threads: int) -> Config:
    return Config(
        num_channels=64,
        num_blocks=5,
        history=1,
        extended_state=True,
        use_repetition_plane=False,
        bitnet=True,
        policy_head_channels=4,
        policy_hidden=2032,
        value_head_channels=16,
        value_hidden=512,
        fast_inference=True,
        value_loss_weight=1.0,
        num_threads=threads,
    )


def init_trunk(model: ChessNet, path: str) -> None:
    """Copy matching trunk tensors + partial first head convs from float model."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck) if isinstance(ck, dict) else ck
    own = model.state_dict()
    copied = 0
    for k, v in sd.items():
        if k in own and own[k].shape == v.shape:
            own[k].copy_(v)
            copied += 1
    # partial copy: policy conv 2 -> 4 channels, value conv 1 -> 16 channels
    def partial_conv(key_w, key_bn_w, key_bn_b, key_bn_m, key_bn_v):
        nonlocal copied
        if key_w not in sd or key_w not in own:
            return
        src = sd[key_w]
        dst = own[key_w]
        n = min(src.shape[0], dst.shape[0])
        dst[:n].copy_(src[:n])
        for kk in (key_bn_w, key_bn_b, key_bn_m, key_bn_v):
            if kk in sd and kk in own and sd[kk].shape[0] >= n:
                own[kk][:n].copy_(sd[kk][:n])
        copied += 1
    partial_conv("policy_head.0.weight", "policy_head.1.weight", "policy_head.1.bias",
                 "policy_head.1.running_mean", "policy_head.1.running_var")
    partial_conv("value_head.0.weight", "value_head.1.weight", "value_head.1.bias",
                 "value_head.1.running_mean", "value_head.1.running_var")
    model.load_state_dict(own)
    print(f"warm-start: copied {copied} tensors from {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\Users\lap\AppData\Local\Temp\opencode\sf_distill\train.jsonl")
    ap.add_argument("--init-trunk", default=SF_CKPT)
    ap.add_argument("--out", default=r"C:\Users\lap\Desktop\chess\checkpoints\bitnet_10m_best.pt")
    ap.add_argument("--out-latest", default=r"C:\Users\lap\AppData\Local\Temp\opencode\sf_distill\bitnet_latest.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--hard-weight", type=float, default=0.3)
    ap.add_argument("--eval-size", type=int, default=5000)
    ap.add_argument("--eval-every-steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    t0 = time.time()
    cfg = build_config(args.threads)
    model = ChessNet(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BitNet model: {n_params:,} params | c={cfg.num_channels} b={cfg.num_blocks} "
          f"ph={cfg.policy_head_channels}x{cfg.policy_hidden} vh={cfg.value_head_channels}x{cfg.value_hidden}",
          flush=True)
    if args.init_trunk and os.path.exists(args.init_trunk):
        init_trunk(model, args.init_trunk)
    model.train()

    planes, legal, soft, vals, fens = load_data(args.data, cfg)
    n = len(planes)
    if n == 0:
        print("no data", flush=True)
        return
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n)
    n_eval = min(args.eval_size, max(1, n // 10))
    eval_idx = perm[:n_eval].tolist()
    train_idx = perm[n_eval:].tolist()
    print(f"data ready {time.time()-t0:.0f}s | train={len(train_idx):,} eval={len(eval_idx):,} "
          f"| eval seed perm same as distill_sf", flush=True)
    print(f"  before: {fmt_metrics(evaluate(model, cfg, planes, legal, soft, vals, eval_idx))}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, (len(train_idx) + args.batch_size - 1) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    step = 0
    best_key = (-1.0, -1.0, -1e9)
    t_train = time.time()

    def save_ckpt(path, iteration=0):
        torch.save({
            "iteration": int(iteration),
            "config": asdict(cfg),
            "model": model.state_dict(),
        }, path)

    def eval_and_save(tag):
        nonlocal best_key
        r = evaluate(model, cfg, planes, legal, soft, vals, eval_idx)
        key = (r["top3"], r["top1"], -r["value_mae"])
        mark = ""
        if key > best_key:
            best_key = key
            save_ckpt(args.out, iteration=step)
            mark = " *BEST"
        save_ckpt(args.out_latest, iteration=step)
        print(f"[eval {tag}] {fmt_metrics(r)}{mark} | best top3 {best_key[0]*100:.2f}% "
              f"top1 {best_key[1]*100:.2f}% mae {-best_key[2]:.3f} | "
              f"elapsed {time.time()-t_train:.0f}s", flush=True)
        return r

    model.train()
    for ep in range(args.epochs):
        random.shuffle(train_idx)
        ep_p = ep_h = ep_v = ep_loss = 0.0
        ep_n = 0
        t_ep = time.time()
        for s in range(0, len(train_idx), args.batch_size):
            sel = train_idx[s:s + args.batch_size]
            if len(sel) < 2:
                continue
            B = len(sel)
            x = torch.from_numpy(planes[sel].astype(np.float32))
            tgt_v = torch.from_numpy(vals[sel])
            mask_np = np.zeros((B, POLICY_SIZE), dtype=np.bool_)
            q_np = np.zeros((B, POLICY_SIZE), dtype=np.float32)
            best_np = np.zeros(B, dtype=np.int64)
            for r, i in enumerate(sel):
                mask_np[r, legal[i]] = True
                for idx, p in soft[i]:
                    q_np[r, idx] = p
                best_np[r] = soft[i][0][0]
            mask = torch.from_numpy(mask_np)
            q = torch.from_numpy(q_np)
            best = torch.from_numpy(best_np)
            logits, v = model(x)
            masked = logits.masked_fill(~mask, -1e9)
            logp = F.log_softmax(masked, dim=1)
            lp_soft = -(q * logp).sum(dim=1).mean()
            lp_hard = F.cross_entropy(masked, best) if args.hard_weight > 0 else torch.zeros(())
            lv = ((v.view(-1) - tgt_v) ** 2).mean()
            loss = (1.0 - args.hard_weight) * lp_soft + args.hard_weight * lp_hard + args.value_weight * lv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            frac = step / max(1, total_steps - 1)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * frac))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.step()
            step += 1
            ep_p += lp_soft.item(); ep_h += lp_hard.item(); ep_v += lv.item()
            ep_loss += loss.item(); ep_n += B
            if step % 100 == 0:
                nb = max(1, ep_n / args.batch_size)
                dt = time.time() - t_ep
                print(f"ep {ep+1}/{args.epochs} step {step}/{total_steps} "
                      f"soft={ep_p/nb:.4f} hard={ep_h/nb:.4f} v={ep_v/nb:.4f} "
                      f"loss={ep_loss/nb:.4f} lr={lr:.2e} {ep_n/max(dt,1e-9):.0f} ex/s "
                      f"elapsed {time.time()-t_train:.0f}s", flush=True)
            if args.eval_every_steps > 0 and step % args.eval_every_steps == 0:
                eval_and_save(f"step {step}")
                model.train()
        eval_and_save(f"epoch {ep+1}")
        model.train()
    print(f"DONE best top3={best_key[0]*100:.2f}% top1={best_key[1]*100:.2f}% "
          f"mae={-best_key[2]:.3f} params={n_params} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
