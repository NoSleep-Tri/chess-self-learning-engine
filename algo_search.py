# -*- coding: utf-8 -*-
"""Thuật toán tìm kiếm cờ tường minh: alpha-beta + quiescence + đánh giá.

Đây là lớp "suy luận như thuật toán" bên cạnh mạng neural:
- Negamax alpha-beta với iterative deepening.
- Quiescence search cho nước ăn/phong cấp (và thoát chiếu) để không bỏ quân.
- Đánh giá: vật chất + piece-square tables + cấu trúc tốt + tượng cặp +
  xe mở cột + vua mid/endgame.
- Sắp nước: ăn quân (MVV-LVA), phong cấp, killer, history; có thể dùng policy
  logits của model làm thứ tự ưu tiên ở root.

Không phụ thuộc PyTorch; chỉ dùng python-chess cho luật.
"""
from __future__ import annotations

import chess

MATE = 100000
INF = 1000000

PIECE_VAL = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def _table(rows):
    out = [0] * 64
    for r in range(8):
        rank_index = 7 - r
        for f in range(8):
            out[rank_index * 8 + f] = rows[r * 8 + f]
    return out


PST_PAWN = _table([
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
])

PST_KNIGHT = _table([
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
])

PST_BISHOP = _table([
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
])

PST_ROOK = _table([
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
])

PST_QUEEN = _table([
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
])

PST_KING_MG = _table([
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
])

PST_KING_EG = _table([
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
])

PST = {
    chess.PAWN: PST_PAWN,
    chess.KNIGHT: PST_KNIGHT,
    chess.BISHOP: PST_BISHOP,
    chess.ROOK: PST_ROOK,
    chess.QUEEN: PST_QUEEN,
}

PHASE_WEIGHT = {
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
}

PASSED_BONUS = (0, 5, 10, 20, 35, 60, 90, 0)


def _sq_for(color, sq):
    # Bảng PST viết theo góc nhìn Trắng (a1 ở dưới); quân Đen lật trục rank.
    return sq if color == chess.WHITE else (sq ^ 56)


def evaluate_white(board: chess.Board) -> int:
    """Đánh giá tĩnh (centipawn), dương = Trắng tốt hơn."""
    score = 0
    phase = 0
    kings = {}
    pawn_files = {chess.WHITE: [0] * 8, chess.BLACK: [0] * 8}
    pawn_squares = {chess.WHITE: [], chess.BLACK: []}
    rooks = {chess.WHITE: [], chess.BLACK: []}
    bishop_count = {chess.WHITE: 0, chess.BLACK: 0}

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP,
                   chess.ROOK, chess.QUEEN):
            for sq in board.pieces(pt, color):
                score += sign * (PIECE_VAL[pt] + PST[pt][_sq_for(color, sq)])
                if pt == chess.PAWN:
                    pawn_files[color][sq & 7] += 1
                    pawn_squares[color].append(sq)
                elif pt == chess.ROOK:
                    rooks[color].append(sq)
                elif pt == chess.BISHOP:
                    bishop_count[color] += 1
                phase += PHASE_WEIGHT.get(pt, 0)
        king_sq = board.king(color)
        if king_sq is not None:
            kings[color] = king_sq

    phase = min(24, phase)
    for color, king_sq in kings.items():
        sign = 1 if color == chess.WHITE else -1
        ks = _sq_for(color, king_sq)
        kscore = (PST_KING_MG[ks] * phase + PST_KING_EG[ks] * (24 - phase)) // 24
        score += sign * kscore

    if bishop_count[chess.WHITE] >= 2:
        score += 30
    if bishop_count[chess.BLACK] >= 2:
        score -= 30

    # Cấu trúc tốt + tốt thông + xe mở cột
    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        enemy = not color
        efiles = pawn_files[enemy]
        for sq in pawn_squares[color]:
            f = sq & 7
            r = sq >> 3
            # cô lập
            left = pawn_files[color][f - 1] if f > 0 else 0
            right = pawn_files[color][f + 1] if f < 7 else 0
            if left == 0 and right == 0:
                score -= sign * 15
            # tốt thông
            rel_rank = r if color == chess.WHITE else 7 - r
            passed = True
            for pf in (f - 1, f, f + 1):
                if pf < 0 or pf > 7 or efiles[pf] == 0:
                    continue
                for esq in board.pieces(chess.PAWN, enemy):
                    if (esq & 7) != pf:
                        continue
                    er = esq >> 3
                    if (color == chess.WHITE and er > r) or \
                       (color == chess.BLACK and er < r):
                        passed = False
                        break
                if not passed:
                    break
            if passed:
                score += sign * PASSED_BONUS[rel_rank]
        for f in range(8):
            cnt = pawn_files[color][f]
            if cnt > 1:
                score -= sign * 12 * (cnt - 1)
        for sq in rooks[color]:
            f = sq & 7
            if pawn_files[color][f] == 0:
                score += sign * (20 if pawn_files[enemy][f] == 0 else 10)
    return score


def evaluate(board: chess.Board) -> int:
    """Đánh giá theo bên đang đi (negamax)."""
    w = evaluate_white(board)
    return w if board.turn == chess.WHITE else -w


class AlgoSearcher:
    def __init__(self, max_depth: int = 3, qdepth: int = 4):
        self.max_depth = max_depth
        self.qdepth = qdepth
        self.history = [[0] * 64 for _ in range(64)]
        self.killers = [[None, None] for _ in range(64)]
        self.nodes = 0

    def _capture_victim(self, board, move):
        if board.is_en_passant(move):
            return chess.PAWN
        return board.piece_type_at(move.to_square)

    def _order_score(self, board, move, ply):
        if board.is_capture(move):
            victim = self._capture_victim(board, move) or chess.PAWN
            attacker = board.piece_type_at(move.from_square) or chess.PAWN
            s = 1000000 + PIECE_VAL[victim] * 10 - PIECE_VAL[attacker]
            if move.promotion:
                s += 800000 + PIECE_VAL.get(move.promotion, 0)
            return s
        if move.promotion:
            return 900000 + PIECE_VAL.get(move.promotion, 0)
        k = self.killers[ply] if ply < len(self.killers) else (None, None)
        if move in k:
            return 800000
        return self.history[move.from_square][move.to_square]

    def _order(self, board, moves, ply):
        return sorted(moves, key=lambda m: self._order_score(board, m, ply),
                      reverse=True)

    def _record_cutoff(self, board, move, ply, depth):
        if board.is_capture(move) or move.promotion:
            return
        k = self.killers[ply] if ply < len(self.killers) else None
        if k is not None:
            if k[0] != move:
                k[1] = k[0]
                k[0] = move
        h = self.history[move.from_square]
        h[move.to_square] = min(50000, h[move.to_square] + depth * depth)

    def _qsearch(self, board, alpha, beta, ply, qd):
        self.nodes += 1
        in_check = board.is_check()
        if not in_check:
            stand = evaluate(board)
            if stand >= beta:
                return beta
            if stand > alpha:
                alpha = stand
        if qd <= 0:
            if not in_check:
                return alpha
            return evaluate(board)
        if in_check:
            moves = list(board.legal_moves)
        else:
            moves = [m for m in board.legal_moves
                     if board.is_capture(m) or m.promotion]
            if not moves:
                return alpha
        moves = self._order(board, moves, ply)
        best = -INF if in_check else alpha
        for m in moves:
            board.push(m)
            score = -self._qsearch(board, -beta, -alpha, ply + 1, qd - 1)
            board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                if alpha >= beta:
                    break
        if best == -INF:
            return -MATE + ply
        return best

    def _negamax(self, board, depth, alpha, beta, ply):
        self.nodes += 1
        if board.halfmove_clock >= 100:
            return 0
        if depth <= 0:
            return self._qsearch(board, alpha, beta, ply, self.qdepth)
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if board.is_check() else 0
        moves = self._order(board, moves, ply)
        best = -INF
        for m in moves:
            board.push(m)
            score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                if alpha >= beta:
                    self._record_cutoff(board, m, ply, depth)
                    break
        return best

    def search(self, board: chess.Board, policy: dict | None = None):
        """Trả (best_move, score, nodes). `policy`: uci -> logit (root order)."""
        self.nodes = 0
        root_moves = list(board.legal_moves)
        if not root_moves:
            return None, 0, 0
        if policy:
            root_moves.sort(key=lambda m: policy.get(m.uci(), -1e9),
                            reverse=True)
        else:
            root_moves = self._order(board, root_moves, 0)
        best_move = root_moves[0]
        best_score = -INF
        for d in range(1, self.max_depth + 1):
            alpha = -INF
            iter_best = None
            iter_score = -INF
            for m in root_moves:
                board.push(m)
                score = -self._negamax(board, d - 1, -INF, -alpha, 1)
                board.pop()
                if score > iter_score:
                    iter_score = score
                    iter_best = m
                if score > alpha:
                    alpha = score
            if iter_best is not None:
                best_move = iter_best
                best_score = iter_score
                root_moves.remove(best_move)
                root_moves.insert(0, best_move)
        return best_move, best_score, self.nodes


def search_best(board: chess.Board, max_depth: int = 3, qdepth: int = 4,
                policy: dict | None = None):
    """Tiện ích: tìm nước tốt nhất bằng thuật toán alpha-beta."""
    s = AlgoSearcher(max_depth=max_depth, qdepth=qdepth)
    return s.search(board, policy=policy)
