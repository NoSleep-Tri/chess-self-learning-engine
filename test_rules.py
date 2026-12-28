"""Kiểm tra luat & logic self-play doi chieu voi python-chess lam chuan."""

import sys
import random

import chess
import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from config import Config
from network import ChessNet
from mcts import run_mcts
from chess_game import (cheap_terminal_value, move_to_index, index_to_move,
                        material_z, POLICY_SIZE, encode_board, NUM_PLANES,
                        BASE_PLANES)
from self_play import play_game

torch.set_num_threads(2)
random.seed(7)
np.random.seed(7)
cfg = Config(num_simulations=4, num_blocks=2, num_channels=16,
             temp_moves=4, max_plies=80,
             opening_random_plies=0, truncated_label="material")
net = ChessNet(cfg)
net.eval()

# ---- 1. Moi nuoc MCTS chon phai hop le; policy target chi bat nuoc hop le ----
checked = 0
for _ in range(25):
    b = chess.Board()
    for _ in range(random.randint(0, 35)):
        if cheap_terminal_value(b) is not None:
            break
        b.push(random.choice(list(b.legal_moves)))

    res = run_mcts(b, [], net, cfg, temperature=0.2, add_noise=True)
    assert abs(float(res.policy_target.sum()) - 1.0) < 1e-5
    legal_idx = {move_to_index(mv, b) for mv in b.legal_moves}
    assert set(np.flatnonzero(res.policy_target)) <= legal_idx
    for mv, p in zip(res.moves, res.move_probs):
        assert mv in b.legal_moves, (b.fen(), mv.uci())
        assert not np.isnan(p) and p >= 0
    checked += 1
print(f"1) MCTS: {checked} vi tri - moi nuoc deu hop le, policy target dung mask")

# ---- 2. cheap_terminal_value phai khop board.outcome() ----
terminal_fens = [
    ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", "chieu het"),
    ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "pat"),
    ("8/8/8/8/8/8/7k/K7 w - - 0 1", "thieu quan"),
    (chess.STARTING_FEN, "chua ket thuc"),
]
for fen, name in terminal_fens:
    b = chess.Board(fen)
    cheap = cheap_terminal_value(b)
    outcome = b.outcome(claim_draw=False)
    if outcome is None or outcome.winner is None:
        expected = None if outcome is None else 0.0
    else:
        expected = 1.0 if outcome.winner == b.turn else -1.0
    assert cheap == expected, (name, fen, cheap, expected)
    print(f"2) {name:16s}: cheap={cheap}, outcome={expected} -> khop")

# ---- 3. Cac truong hop luat dac biet ----
special = [
    ("e2e4 a7a6 e4e5 d7d5", "en passant kha dung"),
    ("e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 e1g1", "nhap thanh"),
    ("8/P6k/8/8/8/8/6p1/K7 w - - 0 1", "phong cap"),
]
for seq, name in special:
    if "/" in seq:
        b = chess.Board(seq)
    else:
        b = chess.Board()
        for u in seq.split():
            b.push_uci(u)
    res = run_mcts(b, [], net, cfg, temperature=0.2, add_noise=True)
    for mv in res.moves:
        assert mv in b.legal_moves
    print(f"3) {name:20s}: {len(res.moves)} nuoc hop le, FEN={b.fen()[:40]}...")

# ---- 3b. En passant ("bat tot qua duong"): ma hoa + MCTS co the chon ----
b = chess.Board()
for u in "e2e4 a7a6 e4e5 d7d5".split():
    b.push_uci(u)
ep = chess.Move.from_uci("e5d6")
assert ep in b.legal_moves
idx = move_to_index(ep, b)
assert index_to_move(idx, b) == ep
import dataclasses
# 60 sims + net random -> en passant thuong KHONG duoc tham (that bai ~50%
# lan chay). 300 sims -> dam bao tham, van nhanh voi net 16-channel.
cfg_deep = dataclasses.replace(cfg, num_simulations=300)
res = run_mcts(b, [], net, cfg_deep, temperature=0.2, add_noise=True)
assert ep in res.moves and res.policy_target[idx] > 0
print("3b) en passant e5d6: ma hoa round-trip ok, MCTS co the chon")

# ---- 4. Self-play chay tron van, example co dang dung ----
examples, info = play_game(net, cfg)
assert info["plies"] > 0
for planes, policy, z, legal in examples:
    assert planes.shape == (cfg.history * 14, 8, 8)
    assert policy.shape == (POLICY_SIZE,)
    assert abs(float(policy.sum()) - 1.0) < 1e-5
    assert -1.0 <= z <= 1.0   # material label co the la +-0.83 (khong chi +-1/0)
    assert legal.ndim == 1 and len(legal) > 0
print(f"4) Self-play: {info}, {len(examples)} examples hop le")

# ---- 5. State representation: side-to-move + castling + en passant ----
assert NUM_PLANES == BASE_PLANES + 6
start = chess.Board()
p = encode_board(start, extended=True)
assert p.shape == (NUM_PLANES, 8, 8)
assert p[12][0, 0] == 1.0 and p[19][0, 0] == 1.0  # white to move
assert all(p[i][0, 0] == 1.0 for i in range(14, 18))  # 4 quyen con nguyen
b = chess.Board()
for u in "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 e1g1".split():
    b.push_uci(u)
p = encode_board(b, extended=True)
assert p[19][0, 0] == 0.0                       # black to move
assert p[14][0, 0] == 0.0                       # white lost kingside castling
assert p[15][0, 0] == 0.0                       # vua da di -> mat ca 2 quyen
b = chess.Board()
for u in "e2e4 a7a6 e4e5 d7d5".split():
    b.push_uci(u)
p = encode_board(b, extended=True)
assert p[18].sum() == 1.0                       # ep square d6 marked
p2 = encode_board(b, extended=False)
assert p2.shape == (BASE_PLANES, 8, 8)
assert p2[12][0, 0] == 1.0                      # side-to-move in base mode
print("5) State: side-to-move, 4 quyen nhap thanh, en passant -> dung")

# ---- 6. Van cat boi max_plies: discard van bo; material giu du lieu + nhan co y nghia ----
cfg_cap = dataclasses.replace(cfg, max_plies=3, truncated_label="discard",
                              opening_random_plies=0)
truncated, info_cap = play_game(net, cfg_cap)
assert info_cap["reason"] == "MAX_PLIES" and truncated == [], info_cap

cfg_mat = dataclasses.replace(cfg, max_plies=3, truncated_label="material",
                              opening_random_plies=0)
kept, info_mat = play_game(net, cfg_mat)
assert info_mat["reason"] == "MAX_PLIES" and len(kept) > 0, info_mat
for planes, policy, z_mat, legal_k in kept:
    assert abs(float(z_mat)) <= 1.0  # nhan material nam trong [-1, 1]
# the khoi diem (quan luc can bang) -> nhan gan 0, khong phai hoa gia/-1
b_start = chess.Board()
assert abs(material_z(b_start)) < 1e-9
b_win = chess.Board()
b_win.remove_piece_at(chess.D1)   # Trang thieu hau -> z am (Den thang hon)
assert material_z(b_win) < -0.5

cfg_open = dataclasses.replace(cfg, max_plies=30, opening_random_plies=6,
                               truncated_label="material")
ex_open, info_open = play_game(net, cfg_open)
assert info_open["plies"] > 0
for planes, policy, z, legal_o in ex_open:
    assert planes.shape == (cfg.history * 14, 8, 8)
    assert abs(float(policy.sum()) - 1.0) < 1e-5
print("6) Van cat: discard bo du lieu; material giu du lieu + nhan can bang; opening ngau nhien hop le")

print("TAT CA KIEM TRA LUAT DEU PASS")
