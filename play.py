"""Đấu với AI đã huấn luyện qua terminal (nhập nước dạng UCI, vd: e2e4)."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import chess
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from chess_game import cheap_terminal_value
from config import Config
from mcts import run_mcts
from network import ChessNet
from trainer import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Đấu với engine đã học")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--simulations", type=int, default=50)
    parser.add_argument("--human", choices=["white", "black"], default="white")
    args = parser.parse_args()

    ckpt = load_checkpoint(args.checkpoint, "cpu")
    config = Config(**ckpt["config"])
    model = ChessNet(config)
    model.load_state_dict(ckpt["model"])
    model.eval()
    cfg = replace(config, num_simulations=args.simulations)

    board = chess.Board()
    human_is_white = args.human == "white"

    print("Bạn:", args.human, "| AI:", "black" if human_is_white else "white")
    print("Nhập nước UCI (vd: e2e4, e7e8q). 'quit' để thoát.\n")

    while cheap_terminal_value(board) is None:
        print(board)
        print(f"{'Bạn' if board.turn == (chess.WHITE if human_is_white else chess.BLACK) else 'AI'} đi "
              f"({'trắng' if board.turn == chess.WHITE else 'đen'})")

        if board.turn == (chess.WHITE if human_is_white else chess.BLACK):
            text = input("> ").strip()
            if text.lower() in ("quit", "exit", "q"):
                print("Tạm biệt!")
                return
            try:
                move = chess.Move.from_uci(text)
            except ValueError:
                print("UCI không hợp lệ. Thử lại.")
                continue
            if move not in board.legal_moves:
                print("Nước không hợp lệ. Thử lại.")
                continue
        else:
            result = run_mcts(board, [], model, cfg,
                              temperature=0.0, add_noise=False)
            if not result.moves:
                break
            move = result.moves[int(result.move_probs.argmax())]
            print(f"AI chọn: {move.uci()}")

        board.push(move)

    print(board)
    value = cheap_terminal_value(board)
    if value == -1.0:
        winner = "đen" if board.turn == chess.WHITE else "trắng"
        print(f"Chiếu hết! Thắng: {winner}")
    else:
        print("Hoà.")


if __name__ == "__main__":
    main()
