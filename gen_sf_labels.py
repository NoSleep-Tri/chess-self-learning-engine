# -*- coding: utf-8 -*-
"""Generate Stockfish-distillation labels: multi-PV top moves + value target.

Samples positions from existing JSONL datasets (openings/middlegames/endgames),
dedups, filters legal non-terminal positions, asks Stockfish for multi-PV, and
writes a JSONL of:
  {"fen":..., "moves":[uci...], "probs":[...], "value": float, "cp": int}
where scores/probs/value are relative to side to move.

Resume-safe: skips FENs already in output file.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import chess
import chess.engine
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

UPLOAD_GLOB = r"C:\Users\lap\AppData\Local\Temp\opencode\uploads\**\*.jsonl"
DEFAULT_FILES = [
    r"C:\Users\lap\AppData\Local\Temp\opencode\uploads\66f2f9b1-f193-48ac-9c82-8ca307f57253\no-sleep\tribui27_dataset.jsonl",
    r"C:\Users\lap\AppData\Local\Temp\opencode\uploads\15f268ba-11ea-45be-8b5d-aaa4c07c965d\no-sleep\peer_dataset.jsonl",
    r"C:\Users\lap\AppData\Local\Temp\opencode\uploads\6a864048-9a1b-4b80-ae04-98e5800f4f91\no-sleep\gm_endgames.jsonl",
]
SF = r"C:\Users\lap\Desktop\chess\stockfish\stockfish.exe"


def collect_fens(files, quotas, seed, out_path):
    """Stratified sample of unique positions (by first 4 FEN fields)."""
    rng = random.Random(seed)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                done.add(" ".join(rec["fen"].split()[:4]))
    total_want = sum(quotas)
    have = len(done)
    print(f"resume: {have} labeled already, target {total_want}", flush=True)
    out = []
    seen = set(done)
    for path, quota in zip(files, quotas):
        if quota <= 0:
            continue
        raw = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    fen = rec["fen"]
                except Exception:
                    continue
                raw.append(fen)
        rng.shuffle(raw)
        take = []
        for fen in raw:
            key = " ".join(fen.split()[:4])
            if key in seen:
                continue
            try:
                b = chess.Board(fen)
            except Exception:
                continue
            if not b.is_valid() or b.is_game_over(claim_draw=False) or not b.legal_moves:
                continue
            seen.add(key)
            take.append(fen)
            if len(take) >= quota:
                break
        print(f"  {os.path.basename(path)}: raw={len(raw):,} selected={len(take):,}/{quota:,}", flush=True)
        out.extend(take)
    # top up remaining from all sources if needed
    if have + len(out) < total_want:
        missing = total_want - have - len(out)
        print(f"  topping up {missing} from all sources", flush=True)
        for path in files:
            if missing <= 0:
                break
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if missing <= 0:
                        break
                    try:
                        rec = json.loads(line)
                        fen = rec["fen"]
                    except Exception:
                        continue
                    key = " ".join(fen.split()[:4])
                    if key in seen:
                        continue
                    try:
                        b = chess.Board(fen)
                    except Exception:
                        continue
                    if not b.is_valid() or b.is_game_over(claim_draw=False) or not b.legal_moves:
                        continue
                    seen.add(key)
                    out.append(fen)
                    missing -= 1
        print(f"  after topup: {len(out)} new positions (labeled total will be {have + len(out)})", flush=True)
    rng.shuffle(out)
    return out


def open_engine(threads, hash_mb):
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": threads, "Hash": hash_mb})
    return eng


def label_one(eng, board, depth, multipv, tau, vscale, timeout):
    n_legal = board.legal_moves.count()
    mpv = max(1, min(multipv, n_legal))
    infos = eng.analyse(board, chess.engine.Limit(depth=depth, time=timeout), multipv=mpv)
    if isinstance(infos, dict):
        infos = [infos]
    scored = []
    seen_moves = set()
    for info in infos:
        pv = info.get("pv") or []
        if not pv:
            continue
        mv = pv[0]
        if mv in seen_moves or mv not in board.legal_moves:
            continue
        seen_moves.add(mv)
        pov = info["score"].pov(board.turn)
        if pov.is_mate():
            m = pov.mate()
            cp = (10000.0 - abs(m)) if m and m > 0 else -(10000.0 - abs(m or 0))
            is_mate = True
        else:
            cp = float(pov.score())
            is_mate = False
        scored.append((mv, cp, is_mate))
    if not scored:
        return None
    # Stockfish multipv order is best first, but sort defensively
    scored.sort(key=lambda x: -x[1])
    cps = np.array([s[1] for s in scored], dtype=np.float64)
    w = np.exp((cps - cps.max()) / float(tau))
    w /= w.sum()
    best_cp, best_mate = scored[0][1], scored[0][2]
    if best_mate:
        value = 1.0 if best_cp > 0 else -1.0
    else:
        value = float(np.tanh(best_cp / float(vscale)))
    return {
        "fen": board.fen(),
        "moves": [s[0].uci() for s in scored],
        "probs": [float(x) for x in w],
        "value": value,
        "cp": int(round(best_cp)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\Users\lap\AppData\Local\Temp\opencode\sf_distill\train.jsonl")
    ap.add_argument("--quota-peer", type=int, default=40000)
    ap.add_argument("--quota-tribui", type=int, default=25000)
    ap.add_argument("--quota-endgames", type=int, default=35000)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--multipv", type=int, default=4)
    ap.add_argument("--tau", type=float, default=50.0)
    ap.add_argument("--vscale", type=float, default=400.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--limit", type=int, default=0, help="debug: max new positions")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # files order: tribui, peer, endgames
    files = [DEFAULT_FILES[0], DEFAULT_FILES[1], DEFAULT_FILES[2]]
    quotas = [args.quota_tribui, args.quota_peer, args.quota_endgames]
    fens = collect_fens(files, quotas, args.seed, args.out)
    if args.limit > 0:
        fens = fens[:args.limit]
    print(f"to label: {len(fens):,} positions | depth={args.depth} multipv={args.multipv} tau={args.tau} threads={args.threads}", flush=True)
    if not fens:
        print("nothing to do", flush=True)
        return

    eng = open_engine(args.threads, args.hash)
    t0 = time.time()
    done = 0
    skipped = 0
    mate_count = 0
    with open(args.out, "a", encoding="utf-8") as fh:
        for i, fen in enumerate(fens):
            board = chess.Board(fen)
            rec = None
            for attempt in range(2):
                try:
                    rec = label_one(eng, board, args.depth, args.multipv,
                                    args.tau, args.vscale, args.timeout)
                    break
                except Exception as ex:
                    print(f"  [warn] analyse failed #{i} attempt {attempt}: {type(ex).__name__}: {str(ex)[:120]}", flush=True)
                    try:
                        eng.quit()
                    except Exception:
                        pass
                    try:
                        eng = open_engine(args.threads, args.hash)
                    except Exception as ex2:
                        print(f"  [fatal] cannot restart engine: {ex2}", flush=True)
                        rec = None
                        break
            if rec is None:
                skipped += 1
            else:
                fh.write(json.dumps(rec) + "\n")
                done += 1
                if abs(rec["value"]) >= 0.999:
                    mate_count += 1
            if (i + 1) % 500 == 0:
                fh.flush()
                dt = time.time() - t0
                rate = (i + 1) / max(dt, 1e-9)
                eta = (len(fens) - i - 1) / max(rate, 1e-9)
                print(f"  {i+1}/{len(fens)} done={done} skip={skipped} mate={mate_count} "
                      f"{dt:.0f}s {rate:.1f} pos/s eta {eta/60:.1f}m", flush=True)
    try:
        eng.quit()
    except Exception:
        pass
    dt = time.time() - t0
    print(f"DONE labeled={done} skipped={skipped} in {dt:.0f}s ({done/max(dt,1e-9):.1f} pos/s) out={args.out}", flush=True)


if __name__ == "__main__":
    main()
