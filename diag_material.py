"""Chẩn đoán: model có HIỂU giá trị các quân cờ không?

1) VALUE: từ vị trí khởi điểm, thêm/bớt từng quân (hậu, xe, tượng, mã, tốt)
   -> value (góc nhìn Trắng) phải tăng/giảm đúng chiều và đúng bậc.
2) POLICY: vị trí có QUÂN ĐỊNH BỊ TREO (ăn miễn phí) -> nước ăn phải xếp top.

Chạy: python diag_material.py [--checkpoint checkpoints/supervised.pt]
"""
from __future__ import annotations

import argparse
import sys

import chess
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from chess_game import board_to_input, move_to_index
from config import Config
from network import ChessNet
from trainer import load_checkpoint

MATERIAL = {"q": 9, "r": 5, "b": 3, "n": 3, "p": 1}


def value_of(model, cfg, fen: str) -> float:
    b = chess.Board(fen)
    x = board_to_input(b, [], cfg.history, cfg.use_repetition_plane,
                       cfg.extended_state)
    _, v = model.predict(x)
    return float(v)  # theo bên đang đi


def rank_move(model, cfg, fen: str, uci: str) -> tuple:
    b = chess.Board(fen)
    mv = chess.Move.from_uci(uci)
    assert mv in b.legal_moves, f"khong hop le: {uci}"
    x = board_to_input(b, [], cfg.history, cfg.use_repetition_plane,
                       cfg.extended_state)
    logits, _ = model.predict(x)
    legal = list(b.legal_moves)
    scored = sorted(((float(logits[move_to_index(m, b)]), m.uci())
                     for m in legal), reverse=True)
    target = dict((u, l) for l, u in scored)[uci]
    rank = [u for _, u in scored].index(uci) + 1
    return rank, len(scored), target, scored[0]


def test_value(model, cfg):
    print("== 1) VALUE: hiểu chênh lệch quân lực? (vị trí Trắng đi, giá trị mong đợi) ==")
    base = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    # (mô tả, FEN, value mong đợi theo Trắng)
    cases = [
        ("cân bằng", base, 0.0),
        ("Trắng thiếu hậu (-9)", 
         "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w kq - 0 1", -1.0),
        ("Đen thiếu hậu (+9)",
         "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1", 1.0),
        ("Trắng thiếu xe (-5)",
         "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w kq - 0 1", -1.0),
        ("Đen thiếu xe (+5)",
         "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1", 1.0),
        ("Trắng thiếu tốt (-1)",
         "rnbqkbnr/1ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", -0.3),
        ("Đen thiếu tốt (+1)",
         "rnbqkbnr/pppp1ppp/8/8/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1", 0.3),
        ("Trắng thiếu mã (-3)",
         "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1", -0.7),
        ("Đen thiếu mã (+3)",
         "rnbqkb1r/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0.7),
    ]
    for name, fen, want in cases:
        v = value_of(model, cfg, fen)
        side = "Trắng" if v > 0.05 else "Đen" if v < -0.05 else "cân bằng"
        print(f"  {name:28s} -> value={v:+.3f}  (mong {'+' if want > 0 else '-' if want < 0 else '~'}"
              f"| thực tế: {side})")


def test_policy(model, cfg):
    print("\n== 2) POLICY: có biết ăn quân TREO không? ==")
    cases = [
        # hậu địch treo trên d4, tốt e3 ăn được (e3d4)
        ("hậu địch treo (d4), Trắng đi",
         "rnb1kbnr/pppp1ppp/8/8/3q4/4P3/PPPP1PPP/RNBQKBNR w KQkq - 0 4", "e3d4"),
        ("hậu địch treo (d5), Đen đi",
         "rnbqkbnr/pppp1ppp/8/3Q4/8/4p3/PPPP1PPP/RNBQKBNR b KQkq - 0 4", "e6d5"),
        ("tượng địch treo (b4), Trắng đi",
         "rnbqkbnr/pppp1ppp/8/8/1b6/2P5/PP1PPPPP/RNBQKBNR w KQkq - 0 4", "c3b4"),
    ]
    for name, fen, uci in cases:
        try:
            rank, n, target, top = rank_move(model, cfg, fen, uci)
        except AssertionError as e:
            print(f"  {name}: SKIP ({e})")
            continue
        flag = "OK" if rank <= 3 else "MISS"
        print(f"  [{flag}] {name}: nuoc an {uci} xep hang {rank}/{n} "
              f"(logit {target:.2f}) | top1={top[1]} ({top[0]:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/supervised.pt")
    args = ap.parse_args()
    ck = load_checkpoint(args.checkpoint)
    cfg = Config(**ck["config"])
    torch.set_num_threads(4)
    model = ChessNet(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"checkpoint: {args.checkpoint} (iteration {ck['iteration']})\n")
    test_value(model, cfg)
    test_policy(model, cfg)


if __name__ == "__main__":
    main()
