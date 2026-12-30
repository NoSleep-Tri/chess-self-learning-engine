# -*- coding: utf-8 -*-
"""Kiểm tra lớp tìm kiếm thuật toán alpha-beta + quiescence (algo_search.py)."""
import sys

import chess

sys.path.insert(0, ".")
from algo_search import MATE, evaluate_white, search_best


def main():
    start = chess.Board()
    assert evaluate_white(start) == 0, "thế cờ ban đầu phải cân bằng"
    m, score, nodes = search_best(start, max_depth=2, qdepth=3)
    assert m is not None and m in start.legal_moves
    assert nodes > 0

    # Chiếu hết hàng cuối: a1a8# (hoặc a1a7+?); depth 1 phải thấy mate ngay.
    mate_board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    m, score, _ = search_best(mate_board, max_depth=1, qdepth=2)
    assert m.uci() == "a1a8", (m.uci(), score)
    assert score >= MATE - 50, score

    # Ăn hậu treo bằng tượng: e4d5.
    cap_board = chess.Board("4k3/8/8/3q4/4B3/8/8/4K3 w - - 0 1")
    m, score, _ = search_best(cap_board, max_depth=1, qdepth=2)
    assert m.uci() == "e4d5", (m.uci(), score)
    assert score > 300, score

    # Vật chất chênh lệch: Trắng hơn hậu phải dương rõ.
    up = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    assert evaluate_white(up) > 500

    # Search không được làm thay đổi board của người gọi.
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    b = chess.Board(fen)
    m, score, _ = search_best(b, max_depth=3, qdepth=4)
    assert m in b.legal_moves
    assert b.fen() == fen

    print("test_algo OK")


if __name__ == "__main__":
    main()
