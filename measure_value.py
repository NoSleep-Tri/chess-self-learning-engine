"""Đo độ tự tin của value head trên 3 loại dữ liệu.

    python measure_value.py                          # checkpoint mặc định
    python measure_value.py --checkpoint checkpoints/iter_00150.pt

Báo cáo phân phối giá trị (trung bình, độ cực đoan, thế cân bằng) cho:
  1. Thế khởi điểm + 20 nước đầu (in-distribution, quan trọng nhất)
  2. Ván do chính mạng tự chơi (self-play, đúng phân phối huấn luyện)
  3. Ván đi ngẫu nhiên (stress test, OOD - vị trí "hoang dã")

Mục tiêu: value không nên bị bão hoà ở ±1, và thế khởi điểm không nên
được chấm gần như chắc thắng (+0.99) khi thực tế cờ mới bắt đầu.
"""
from __future__ import annotations

import argparse
import random
import sys

import chess
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from chess_game import board_to_input
from config import Config
from mcts import run_mcts
from network import ChessNet
from trainer import load_checkpoint


def collect_positions(model, config, n_random_games: int = 6,
                      n_selfplay_games: int = 3, seed: int = 7):
    """Trả về dict tên loại -> list[board]."""
    random.seed(seed)
    np.random.seed(seed)
    out = {"openings": [], "selfplay": [], "random_play": []}

    # (1) Thế khởi điểm và các vị trí 20 nước đầu
    b = chess.Board()
    out["openings"].append(b.copy())
    for _ in range(20):
        moves = list(b.legal_moves)
        if not moves:
            break
        b.push(random.choice(moves))
        out["openings"].append(b.copy())

    # (2) Ván self-play bằng MCTS của chính mạng (ít lượt cho nhanh)
    fast = Config(**{**config.__dict__, "num_simulations": 8,
                     "games_per_iteration": 1,
                     "opening_random_plies": 4, "max_plies": 80})
    for _ in range(n_selfplay_games):
        board = chess.Board()
        for _ply in range(40):
            if board.outcome() is not None or not list(board.legal_moves):
                break
            out["selfplay"].append(board.copy())
            r = run_mcts(board, [], model, fast, temperature=0.5, add_noise=False)
            if not r.moves:
                break
            board.push(r.moves[int(np.argmax(r.move_probs))])

    # (3) Ván đi ngẫu nhiên (vị trí hoang dã - OOD)
    for _ in range(n_random_games):
        board = chess.Board()
        for _ply in range(60):
            if board.outcome() is not None:
                break
            moves = list(board.legal_moves)
            if not moves:
                break
            if _ply % 8 == 0:
                out["random_play"].append(board.copy())
            board.push(random.choice(moves))
    return out


def evaluate(model, config, boards):
    vals, white_vals, black_vals = [], [], []
    for b in boards:
        x = board_to_input(b, [], config.history,
                           config.use_repetition_plane, config.extended_state)
        _, v = model.predict(x)
        vals.append(v)
        (white_vals if b.turn == chess.WHITE else black_vals).append(v)
    return np.array(vals), np.array(white_vals), np.array(black_vals)


def report(name: str, vals: np.ndarray, w: np.ndarray, bl: np.ndarray) -> None:
    if len(vals) == 0:
        print(f"  {name:12s}: (khong co du lieu)")
        return
    ext = float((np.abs(vals) > 0.9).mean() * 100)
    bal = float((np.abs(vals) < 0.2).mean() * 100)
    print(f"  {name:12s}: n={len(vals):4d} | mean={vals.mean():+.3f} "
          f"| |v| avg={np.abs(vals).mean():.3f} | sat(|v|>0.9)={ext:5.1f}% "
          f"| can bang(|v|<0.2)={bal:5.1f}%")
    if len(w) and len(bl):
        print(f"  {'':12s}  Trang di: {w.mean():+.3f} (n={len(w)}) | "
              f"Den di: {bl.mean():+.3f} (n={len(bl)})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Do do tu tin cua value head")
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    args = ap.parse_args()

    ck = load_checkpoint(args.checkpoint)
    config = Config(**ck["config"])
    torch_threads = config.num_threads
    import torch
    torch.set_num_threads(torch_threads)
    model = ChessNet(config)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"Checkpoint: {args.checkpoint} | iteration {ck['iteration']} | "
          f"value_label_scale={getattr(config, 'value_label_scale', 1.0)}")

    start = chess.Board()
    x = board_to_input(start, [], config.history, config.use_repetition_plane,
                       config.extended_state)
    _, v0 = model.predict(x)
    print(f"The khoi diem: value = {v0:+.3f} "
          f"({'Trang tot hon' if v0 > 0.15 else 'Den tot hon' if v0 < -0.15 else 'can bang'})")

    groups = collect_positions(model, config)
    for name, boards in groups.items():
        vals, w, bl = evaluate(model, config, boards)
        report(name, vals, w, bl)


if __name__ == "__main__":
    main()
