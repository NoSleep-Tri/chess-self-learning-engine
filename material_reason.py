# -*- coding: utf-8 -*-
"""Explicit material-preservation reasoning (không học thế cờ).

Ý tưởng: thay vì để mạng tự đoán "thế cờ này tốt/xấu", module này cho engine
suy luận trực tiếp về việc giữ quân:

  - SEE (Static Exchange Evaluation): nếu ăn quân / bị ăn quân thì sau chuỗi
    ăn-đổi-net còn lại bao nhiêu quân (tính bằng pawn).
  - move_safety(board, move): sau nước đi của ta, đối phương có thể ăn quân
    nào lời nhất (SEE > 0)? Ta có ăn được quân nào lời không? => điểm "an toàn
    quân đội" của nước đi.
  - best_capture_fast(board): nước ăn quân lời nhất cho bên ĐANG ĐI (dùng
    trong MCTS leaf quiescence: khi đối phương được đi ở lá cây tìm kiếm,
    quân ta treo sẽ bị trừ đúng giá trị ngay, không cần mạng đoán).

Bản `see_fast` dùng attackers_mask + swap-list nhỏ, nhanh hơn nhiều so với
bản push/copy bàn cờ, để gọi được ở mọi leaf MCTS.
"""
from __future__ import annotations

import chess

PIECE_VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

# Giá trị dùng riêng cho SEE: vua không bao giờ bị ăn thật -> đắt nhất để
# không bị chọn làm quân ăn rẻ nhất khi còn quân khác.
_SEE_VALUE = dict(PIECE_VALUE)
_SEE_VALUE[chess.KING] = 100


def piece_value(piece) -> int:
    return PIECE_VALUE.get(piece.piece_type, 0) if piece is not None else 0


def _see_piece_value(board: chess.Board, sq: int) -> int:
    p = board.piece_at(sq)
    return _SEE_VALUE.get(p.piece_type, 0) if p is not None else 0


def _captured_value(board: chess.Board, move: chess.Move) -> int:
    if not board.is_capture(move):
        return 0
    cap = board.piece_at(move.to_square)
    if cap is None:            # en passant
        return 1
    return PIECE_VALUE.get(cap.piece_type, 0)


def _pick_cheapest(board: chess.Board, mask: int):
    """Quân rẻ nhất trong bitboard `mask` -> (value, square)."""
    best_v = 999
    best_sq = -1
    m = mask
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        m ^= lsb
        v = _see_piece_value(board, sq)
        if v < best_v:
            best_v, best_sq = v, sq
    return best_v, best_sq


def _see_rec(board: chess.Board, side: bool, on_sq_value: int,
             att_w: int, att_b: int, depth: int) -> int:
    """Net gain (pawn units) của `side` nếu tiếp tục chuỗi ăn trên ô hiện tại.

    `on_sq_value` là giá trị quân đang nằm trên ô mà `side` có thể ăn.
    Trả về >= 0 (side có thể dừng, không ăn).
    """
    mask = att_w if side == chess.WHITE else att_b
    if not mask or depth <= 0:
        return 0
    v, sq = _pick_cheapest(board, mask)
    bit = 1 << sq
    if side == chess.WHITE:
        att_w &= ~bit
    else:
        att_b &= ~bit
    opp_net = _see_rec(board, not side, v, att_w, att_b, depth - 1)
    return max(0, on_sq_value - opp_net)


def see_fast(board: chess.Board, move: chess.Move, max_depth: int = 6) -> int:
    """SEE nhanh cho nước ăn `move` của bên đang đi (pawn units).

    Dùng attackers_mask (không copy/push bàn cờ). Xấp xỉ: bỏ qua x-ray sau
    khi quân rút khỏi ô xuất phát và ghim cờ; đủ tốt cho heuristic material.
    """
    if not board.is_capture(move):
        return 0
    victim = _captured_value(board, move)
    mover = board.piece_at(move.from_square)
    mover_val = _SEE_VALUE.get(mover.piece_type, 0) if mover is not None else 0
    sq = move.to_square
    att_w = board.attackers_mask(chess.WHITE, sq)
    att_b = board.attackers_mask(chess.BLACK, sq)
    bit = 1 << move.from_square
    if board.turn == chess.WHITE:
        att_w &= ~bit
    else:
        att_b &= ~bit
    opp_net = _see_rec(board, not board.turn, mover_val, att_w, att_b,
                       max_depth - 1)
    return victim - opp_net


def best_capture_fast(board: chess.Board, max_depth: int = 6):
    """Nước ăn quân lời nhất (SEE > 0) cho bên đang đi -> (gain, move|None)."""
    best, best_mv = 0, None
    for m in board.generate_pseudo_legal_captures():
        if not board.is_legal(m):
            continue
        g = see_fast(board, m, max_depth)
        if g > best:
            best, best_mv = g, m
    return best, best_mv


def _has_capture_to(board: chess.Board, sq: int, color: bool) -> bool:
    for m in board.generate_pseudo_legal_captures():
        if m.to_square == sq and board.is_legal(m):
            return True
    return False


def _exchange_from(board: chess.Board, sq: int, side: bool, depth: int) -> int:
    """Bản SEE đầy đủ cũ (giữ lại để đối chiếu/kiểm thử)."""
    if depth <= 0:
        return 0
    cap_at_sq = board.piece_at(sq)
    if cap_at_sq is None:
        return 0
    best = 0
    for m in board.generate_pseudo_legal_captures():
        if m.to_square != sq or not board.is_legal(m):
            continue
        gain = piece_value(cap_at_sq)
        b = board.copy(stack=False)
        b.push(m)
        opp = b.turn
        if depth <= 1 or not _has_capture_to(b, sq, opp):
            val = gain
        else:
            val = gain - max(0, _exchange_from(b, sq, opp, depth - 1))
        if val > best:
            best = val
    return best


def see(board: chess.Board, move: chess.Move, max_depth: int = 6) -> int:
    """SEE đầy đủ (push/copy bàn cờ), dùng để đối chiếu see_fast."""
    if not board.is_capture(move):
        return 0
    cap = board.piece_at(move.to_square)
    captured_value = 1 if cap is None else piece_value(cap)
    b = board.copy(stack=False)
    b.push(move)
    sq = move.to_square
    opp = b.turn
    if not _has_capture_to(b, sq, opp) or max_depth <= 1:
        return captured_value
    return captured_value - max(0, _exchange_from(b, sq, opp, max_depth - 1))


def best_capture_gain(board: chess.Board, color: bool, max_depth: int = 6):
    """(gain, move) cho `color` (chỉ hỗ trợ color == bên đang đi)."""
    if board.turn != color:
        return 0, None
    return best_capture_fast(board, max_depth)


def move_safety(board: chess.Board, move: chess.Move, max_depth: int = 4) -> float:
    """Điểm 'tư duy giữ quân' (pawn units) của nước `move` (bên đang đi).

    = (vật chất thô ta ăn được ngay bằng move)
      - (vật chất tối đa đối phương ăn lời được sau khi move được đi, SEE).

    Ví dụ:
      - Nước đang để hậu bị ăn miễn phí: ≈ -9.
      - Nước đang để mã bị ăn: ≈ -3.
      - Nước rút quân khỏi đòn, hoặc ăn quân an toàn: ≥ 0.
      - Nước hy sinh quân để ăn lại: SEE net đã tính, gần 0 nếu đổi sòng phẳng.
    """
    own_raw = _captured_value(board, move)
    b = board.copy(stack=False)
    b.push(move)
    if b.is_checkmate():
        return 100.0 - 0.01 * b.ply()
    if b.is_stalemate() or b.is_insufficient_material():
        return 0.0
    opp_gain, _ = best_capture_fast(b, max_depth)
    # Có thể bị chiếu/ép không tính ở đây (NN/MCTS lo phần chiến thuật sâu).
    return float(own_raw - opp_gain)


def position_risk(board: chess.Board, max_depth: int = 4):
    """(gain cho bên đi, nguy cơ mất quân nếu nhường lượt) — pawn units."""
    gain, _ = best_capture_fast(board, max_depth)
    b = board.copy(stack=False)
    b.turn = not b.turn
    b.ep_square = None
    b.clear_stack()
    risk, _ = best_capture_fast(b, max_depth)
    return gain, risk
