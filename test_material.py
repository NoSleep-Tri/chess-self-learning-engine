# -*- coding: utf-8 -*-
"""Kiểm tra module tư duy giữ quân (SEE / material guard / leaf quiescence)."""
import sys
import math

import chess
import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from config import Config
from mcts import (Node, _apply_capture_bonus, _shape_material_prior,
                  run_mcts)
from material_reason import (best_capture_fast, move_safety, see, see_fast)
from network import ChessNet


def check_see():
    # tốt ăn tốt miễn phí
    b = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    m = chess.Move.from_uci("e4d5")
    assert see_fast(b, m) == 1 == see(b, m)
    assert move_safety(b, m) == 1.0
    # tốt ăn tốt có mã đối phương ăn lại -> đổi sòng phẳng (0)
    b = chess.Board("4k3/2n5/8/3p4/4P3/8/8/4K3 w - - 0 1")
    m = chess.Move.from_uci("e4d5")
    assert see_fast(b, m) == 0 == see(b, m)
    assert move_safety(b, m) == 0.0
    # hậu ăn tốt bị tốt bảo vệ -> mất hậu, SEE âm sâu
    b = chess.Board("4k3/8/3p4/4p3/8/8/8/3QK3 w - - 0 1")
    b = chess.Board("4k3/8/8/3p4/4Q3/8/8/4K3 w - - 0 1")
    m = chess.Move.from_uci("e4d5")   # không có quân bảo vệ -> +1
    assert see_fast(b, m) == 1
    b = chess.Board("4k3/8/2p5/3p4/4Q3/8/8/4K3 w - - 0 1")
    m = chess.Move.from_uci("e4d5")   # tốt c6 bảo vệ d5 -> -8
    assert see_fast(b, m) == -8, see_fast(b, m)
    # nước đi để hậu bị ăn miễn phí so với nước rút hậu
    b = chess.Board("4k3/8/8/8/8/8/4r3/4QK2 w - - 0 1")
    hang = chess.Move.from_uci("e1d2")
    if hang in b.legal_moves:
        assert move_safety(b, hang) <= -8
    safe = chess.Move.from_uci("e1e2")
    if safe in b.legal_moves:
        assert move_safety(b, safe) >= -1.0


def check_best_capture():
    b = chess.Board("4k3/8/8/8/4q3/8/8/4K3 w - - 0 1")
    # vua trắng đang bị chiếu nhưng không ăn được hậu -> không có capture
    g, mv = best_capture_fast(b)
    assert g == 0 and mv is None
    b = chess.Board("4k3/8/8/4q3/3P4/8/8/4K3 w - - 0 1")
    g, mv = best_capture_fast(b)
    assert g == 9 and mv is not None and mv.uci() == "d4e5"
    # quân đang treo: bên đang đi ăn hậu miễn phí
    b = chess.Board("4k3/8/8/8/4q3/8/4Q3/4K3 w - - 0 1")
    g, mv = best_capture_fast(b)
    assert g == 9 and mv is not None and mv.uci() == "e2e4"


def check_prior_shaping():
    board = chess.Board("4k3/8/8/8/8/8/4r3/4QK2 w - - 0 1")
    moves = list(board.legal_moves)
    probs = np.full(len(moves), 1.0 / len(moves))
    shaped = _shape_material_prior(board, moves, probs, 0.6)
    assert abs(float(shaped.sum()) - 1.0) < 1e-9
    # nước để hậu bị ăn (e1d2 nếu hợp lệ) phải bị hạ prior so với nước an toàn
    idx = {m.uci(): i for i, m in enumerate(moves)}
    if "e1d2" in idx:
        assert shaped[idx["e1d2"]] < probs[idx["e1d2"]] * 0.5
    # nước ăn quân an toàn phải được nâng (nếu có)
    if "e1e2" in idx:
        assert shaped[idx["e1e2"]] > shaped[idx["e1d2"]]


def check_capture_bonus():
    assert _apply_capture_bonus(0.0, 0, 1.0) == 0.0
    v1 = _apply_capture_bonus(0.0, 1, 0.7)
    v3 = _apply_capture_bonus(0.0, 3, 0.7)
    v9 = _apply_capture_bonus(0.0, 9, 0.7)
    assert 0.0 < v1 < v3 < v9 < 1.0
    assert abs(v1 - math.tanh(0.25 * 0.7)) < 1e-9
    assert _apply_capture_bonus(0.999, 9, 1.0) <= 1.0


def check_mcts_flags():
    torch.manual_seed(0)
    cfg = Config(num_simulations=24, num_channels=16, num_blocks=1,
                 mcts_batch=8, material_guard=True, material_guard_beta=0.6,
                 material_quiescence=True, material_quiescence_scale=0.7,
                 mcts_endgame_shaping=False)
    net = ChessNet(cfg)
    net.eval()

    # test vị trí: nước e1d2 treo hậu; guard + quiescence không được chọn nó
    board = chess.Board("4k3/8/8/8/8/8/4r3/4QK2 w - - 0 1")
    res = run_mcts(board, [], net, cfg, temperature=0.0, add_noise=False)
    assert res.moves and res.move_probs.sum() > 0.99
    counts = {m: res.root.children[m].N for m in res.moves}
    best = max(counts, key=counts.get)
    assert best in board.legal_moves
    if "e1d2" in {m.uci() for m in res.moves}:
        assert best.uci() != "e1d2"
    # reuse root: không nhân đôi guard, không crash, vẫn hợp lệ
    res2 = run_mcts(board, [], net, cfg, temperature=0.0, add_noise=False,
                    reuse_root=res.root)
    assert res2.moves and res2.move_probs.sum() > 0.99
    assert all(m in board.legal_moves for m in res2.moves)
    # nếu root đã terminal (không nước) -> rỗng, không crash
    mate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    res3 = run_mcts(mate, [], net, cfg, temperature=0.0, add_noise=False)
    assert not res3.moves


if __name__ == "__main__":
    check_see()
    check_best_capture()
    check_prior_shaping()
    check_capture_bonus()
    check_mcts_flags()
    print("test_material OK")
