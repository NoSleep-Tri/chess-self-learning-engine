# -*- coding: utf-8 -*-
"""Kiểm tra vòng tự sửa: nháp (policy) -> phê bình (alpha-beta + SEE) -> sửa."""
import sys

import chess

sys.path.insert(0, ".")
from refine_reasoner import refine_search


def main():
    # 1) Bản nháp policy là nước treo tượng; vòng sửa phải bắt lỗi và đổi sang ăn hậu.
    cap = chess.Board("4k3/8/8/3q4/4B3/8/8/4K3 w - - 0 1")
    fen0 = cap.fen()
    seen = []
    res = refine_search(
        cap,
        policy={"e1f1": 0.99, "e4d5": 0.01},
        max_depth=3,
        qdepth=4,
        on_step=seen.append,
    )
    assert res.draft_move is not None and res.draft_move.uci() == "e1f1", res.draft_move
    assert res.best_move is not None and res.best_move.uci() == "e4d5", res.best_move
    assert len(res.steps) == 2, len(res.steps)
    assert len(seen) == 2
    assert cap.fen() == fen0, "refine_search không được làm đổi board gốc"
    assert any("treo" in line for line in res.trace), res.trace
    assert res.score > 300, res.score
    assert res.nodes > 0

    # 2) Bản nháp là chiếu hết: giữ nguyên và ghi chú 'chiếu hết'.
    mate = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    res2 = refine_search(mate, policy={"h2h3": 0.9, "a1a8": 0.1},
                         max_depth=2, qdepth=2)
    assert res2.draft_move.uci() == "h2h3"
    assert res2.best_move.uci() == "a1a8", res2.best_move
    assert any("chiếu hết" in line for line in res2.trace), res2.trace
    assert res2.score >= 99000, res2.score

    # 3) Cùng điểm/safety thì ưu tiên bản nháp policy (tie-break ổn định).
    start = chess.Board()
    r3 = refine_search(start, policy={"a2a3": 0.99, "h2h3": 0.01},
                       max_depth=1, qdepth=1)
    assert r3.best_move in start.legal_moves
    assert r3.draft_move.uci() == "a2a3"

    # 4) Không có policy vẫn chạy và trả nước hợp lệ; có thể gọi 1 vòng.
    r4 = refine_search(chess.Board(), policy=None, max_depth=1, qdepth=2)
    assert r4.best_move in chess.Board().legal_moves
    assert len(r4.steps) == 1
    assert r4.draft_move is not None
    assert r4.best_move == r4.steps[-1].best_move

    print("test_refine OK")


if __name__ == "__main__":
    main()
