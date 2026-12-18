"""Kiểm tra mã hoá/giải mã nước đi (round-trip) trên nhiều vị trí."""

import sys

import chess

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from chess_game import move_to_index, index_to_move, POLICY_SIZE

FENS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/P6k/8/8/8/8/6p1/K7 w - - 0 1",  # phong cấp trắng
    "k7/8/8/8/8/8/6P1/7K w - - 0 1",
    "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
]

total = 0
for fen in FENS:
    board = chess.Board(fen)
    indices = set()
    for move in board.legal_moves:
        idx = move_to_index(move, board)
        decoded = index_to_move(idx, board)
        assert decoded == move, (fen, move.uci(), idx, decoded)
        assert idx not in indices, (fen, "duplicate index", idx)
        indices.add(idx)
        total += 1
    print(f"OK {fen[:30]:30s}: {len(indices)} nước")

# Thử thêm nhiều vị trí ngẫu nhiên
import random
random.seed(0)
for _ in range(50):
    board = chess.Board()
    for _ in range(random.randint(0, 30)):
        moves = list(board.legal_moves)
        if not moves or board.outcome() is not None:
            break
        board.push(random.choice(moves))
    for move in board.legal_moves:
        idx = move_to_index(move, board)
        assert index_to_move(idx, board) == move, (board.fen(), move.uci())

print(f"Tất cả OK. Đã kiểm tra > {total} nước + 50 vị trí ngẫu nhiên.")
print("POLICY_SIZE =", POLICY_SIZE)
