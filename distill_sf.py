# -*- coding: utf-8 -*-
"""Distill Stockfish multi-PV labels into ChessNet (soft policy + value).

Input JSONL from gen_sf_labels.py:
  {"fen":..., "moves":[uci...], "probs":[...], "value": float, "cp": int}

Loss = soft-CE(q_teacher, p_legal) + hard_weight * CE(best_move)
       + value_weight * MSE(value, target)

Saves best state_dict (by top3/top1/value MAE on held-out split) and latest.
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

import chess
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\lap\Desktop\chess")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

from chess_game import POLICY_SIZE, encode_board, legal_moves_indices, move_to_index
from config import Config
from network import ChessNet

BASE_CKPT = r"C:\Users\lap\Desktop\chess\checkpoints\boost_full.pt"
INIT_STATE = r"C:\Users\lap\Desktop\chess\checkpoints\top3_best.pt"


def load_base(init_state, config_from):
    ck = torch.load(config_from, map_location="cpu", weights_only=False)
    cfg = Config(**ck["config"])
    model = ChessNet(cfg)
    sd = ck["model"]
    if init_state:
        sd0 = torch.load(init_state, map_location="cpu", weights_only=False)
        if isinstance(sd0, dict) and "model" in sd0 and isinstance(sd0["model"], dict):
            sd0 = sd0["model"]
        # keep reply_head from base if init lacks it
        merged = dict(sd)
        merged.update(sd0)
        sd = merged
        print(f"init from {init_state}", flush=True)
    else:
        print(f"init from {config_from}", flush=True)
    model.load_state_dict(sd, strict=False)
    return model, cfg


def load_data(path, cfg):
    planes_list = []
    legal_list = []
    soft_list = []   # list of list[(idx, prob)]
    val_list = []
    fens = []
    bad = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                board = chess.Board(rec["fen"])
                if not board.is_valid() or board.is_game_over(claim_draw=False):
                    bad += 1
                    continue
                moves, indices = legal_moves_indices(board)
                legal_set = set(indices)
                soft = []
                move_to_i = {mv.uci(): i for mv, i in zip(moves, indices)}
                for uci, p in zip(rec["moves"], rec["probs"]):
                    if uci not in move_to_i:
                        continue
                    soft.append((move_to_i[uci], float(p)))
                if not soft:
                    bad += 1
                    continue
                ssum = sum(p for _, p in soft)
                if ssum <= 0:
                    bad += 1
                    continue
                soft = [(i, p / ssum) for i, p in soft]
                # sort by prob desc (best move first)
                soft.sort(key=lambda x: -x[1])
                planes = encode_board(board, cfg.use_repetition_plane, cfg.extended_state).astype(np.float16)
            except Exception:
                bad += 1
                continue
            planes_list.append(planes)
            legal_list.append(np.asarray(indices, dtype=np.int64))
            soft_list.append(soft)
            val_list.append(float(rec["value"]))
            fens.append(rec["fen"])
    print(f"loaded {len(planes_list):,} samples ({bad} skipped)", flush=True)
    planes = np.stack(planes_list) if planes_list else np.zeros((0, 20, 8, 8), np.float16)
    vals = np.asarray(val_list, dtype=np.float32)
    return planes, legal_list, soft_list, vals, fens


@torch.no_grad()
def evaluate(model, cfg, planes, legal, soft, vals, idxs, batch_size=512):
    model.eval()
    h1 = h3 = h5 = n = 0
    v_ok = v_n = 0
    v_abs = 0.0
    v_sum_abs = 0.0
    for s in range(0, len(idxs), batch_size):
        sel = idxs[s:s + batch_size]
        x = torch.from_numpy(planes[sel].astype(np.float32))
        logits, v = model(x)
        logits = logits.numpy()
        v = v.numpy().reshape(-1)
        for r, i in enumerate(sel):
            target = soft[i][0][0]
            lg = logits[r][legal[i]]
            rank = int((lg > logits[r][target]).sum()) + 1
            h1 += rank == 1
            h3 += rank <= 3
            h5 += rank <= 5
            n += 1
            pred = float(v[r])
            tv = float(vals[i])
            if abs(tv) >= 0.05:
                v_ok += (1 if pred > 0 else -1) == (1 if tv > 0 else -1)
                v_n += 1
            v_abs += abs(pred - tv)
            v_sum_abs += abs(tv)
    model.train()
    return {
        "top1": h1 / max(1, n),
        "top3": h3 / max(1, n),
        "top5": h5 / max(1, n),
        "value_sign": v_ok / max(1, v_n),
        "value_mae": v_abs / max(1, n),
        "value_base_mae": v_sum_abs / max(1, n),
        "n": n,
    }


def fmt_metrics(r):
    return (f"top-1 {r['top1']*100:.1f}% | top-3 {r['top3']*100:.1f}% | "
            f"top-5 {r['top5']*100:.1f}% | value sign {r['value_sign']*100:.1f}% | "
            f"MAE {r['value_mae']:.3f} (base {r['value_base_mae']:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\Users\lap\AppData\Local\Temp\opencode\sf_distill\train.jsonl")
    ap.add_argument("--config-from", default=BASE_CKPT)
    ap.add_argument("--init-state", default=INIT_STATE)
    ap.add_argument("--out", default=r"C:\Users\lap\Desktop\chess\checkpoints\sf_distill_best.pt")
    ap.add_argument("--out-latest", default=r"C:\Users\lap\AppData\Local\Temp\opencode\sf_distill\sf_latest.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--hard-weight", type=float, default=0.3)
    ap.add_argument("--eval-size", type=int, default=5000)
    ap.add_argument("--eval-every-steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    t0 = time.time()
    model, cfg = load_base(args.init_state, args.config_from)
    cfg.num_threads = args.threads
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
    print(f"data ready {time.time()-t0:.0f}s | train={len(train_idx):,} eval={len(eval_idx):,}", flush=True)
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

    def eval_and_save(tag, force=False):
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
          f"mae={-best_key[2]:.3f} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
