# -*- coding: utf-8 -*-
"""Suy luận lặp: sinh bản nháp (chưa phán xét) -> phê bình -> sửa dần.

Ý tưởng lấy cảm hứng từ mô hình sinh văn bản rồi tự sửa: ở đây "bản nháp" là
nước đi do policy neural (hoặc thứ tự nước) đề xuất mà chưa kiểm tra; các vòng
sau dùng alpha-beta + quiescence và bộ phê bình vật chất (SEE/move_safety) để
sửa dần cho tới nước cuối cùng.

Không phụ thuộc PyTorch; dùng python-chess cho luật và algo_search cho tìm kiếm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import chess

from algo_search import AlgoSearcher, INF
from material_reason import move_safety


@dataclass
class Candidate:
    move: chess.Move
    score: int
    safety: float
    rank: float
    note: str = ""
    prior: float = 0.0


@dataclass
class RefineStep:
    round_no: int
    depth: int
    draft_move: Optional[chess.Move]
    best_move: Optional[chess.Move]
    best_score: int
    candidates: List[Candidate] = field(default_factory=list)
    text: str = ""


@dataclass
class RefineResult:
    best_move: Optional[chess.Move]
    score: int
    nodes: int
    steps: List[RefineStep] = field(default_factory=list)
    trace: List[str] = field(default_factory=list)
    draft_move: Optional[chess.Move] = None


def _piece_name(piece_type: Optional[int]) -> str:
    if piece_type is None:
        return "quân"
    return {
        chess.PAWN: "tốt", chess.KNIGHT: "mã", chess.BISHOP: "tượng",
        chess.ROOK: "xe", chess.QUEEN: "hậu", chess.KING: "vua",
    }.get(piece_type, "quân")


def _policy_move(policy: Optional[Dict[str, float]],
                 legal: List[chess.Move]) -> Optional[chess.Move]:
    if not policy:
        return None
    best = None
    best_val = -1e30
    for m in legal:
        v = policy.get(m.uci())
        if v is not None and v > best_val:
            best_val = v
            best = m
    return best


def _policy_top(policy: Optional[Dict[str, float]],
                legal: List[chess.Move], k: int) -> List[chess.Move]:
    if not policy:
        return []
    scored = [(policy.get(m.uci(), -1e30), m) for m in legal]
    scored.sort(key=lambda x: (-x[0], x[1].uci()))
    return [m for _, m in scored[:k]]


def _critique(board: chess.Board, c: Candidate) -> None:
    """Ghi chú phê bình cho một nước ứng viên."""
    notes = []
    after = board.copy(stack=False)
    after.push(c.move)
    mate = after.is_checkmate()
    if mate:
        notes.append("chiếu hết")
    else:
        if c.safety <= -1.0:
            notes.append(f"treo ~{abs(c.safety):.1f} pawn")
        elif c.safety >= 0.75:
            notes.append(f"an toàn +{c.safety:.1f}")
        if after.is_check():
            notes.append("gây chiếu")
    if c.move.promotion:
        notes.append("phong cấp " + _piece_name(c.move.promotion))
    if board.is_en_passant(c.move):
        notes.append("ăn qua đường")
    elif board.is_capture(c.move):
        victim = board.piece_type_at(c.move.to_square)
        notes.append("ăn " + _piece_name(victim))
    c.note = ", ".join(notes) if notes else "ổn định"


def refine_search(board: chess.Board,
                  policy: Optional[Dict[str, float]] = None,
                  max_depth: int = 4,
                  qdepth: int = 4,
                  candidate_k: int = 5,
                  policy_k: int = 3,
                  safety_penalty: float = 15.0,
                  on_step=None) -> RefineResult:
    """Tìm nước theo vòng: nháp -> phê bình -> sửa -> sâu hơn.

    `policy`: dict uci -> logit/xác suất (càng cao càng ưu tiên), có thể None.
    `safety_penalty`: trừ cp cho mỗi pawn safety âm khi xếp hạng ứng viên.
    """
    legal = list(board.legal_moves)
    if not legal:
        return RefineResult(best_move=None, score=0, nodes=0)

    if max_depth <= 1:
        depths = [max(1, max_depth)]
    else:
        depths = list(range(2, max_depth + 1))

    searcher = AlgoSearcher(max_depth=max(depths), qdepth=qdepth)
    ordered = searcher._order(board, legal, 0)
    draft = _policy_move(policy, legal)
    if draft is None:
        draft = ordered[0]

    trace: List[str] = []
    if policy and draft is not None:
        trace.append(f"Bản nháp 0 (chưa phán xét): {draft.uci()} "
                     f"(policy ưu tiên nhất)")
    else:
        trace.append(f"Bản nháp 0 (chưa phán xét): {draft.uci()}")
    steps: List[RefineStep] = []
    previous_best = draft
    pool = list(legal)

    for round_no, depth in enumerate(depths, 1):
        # Loại trùng giữ thứ tự
        seen = set()
        unique_pool = []
        for m in pool:
            if m.uci() not in seen:
                seen.add(m.uci())
                unique_pool.append(m)
        scored: List[Candidate] = []
        for m in unique_pool:
            board.push(m)
            try:
                score = -searcher._negamax(board, depth - 1, -INF, INF, 1)
            finally:
                board.pop()
            safety = float(move_safety(board, m, 4))
            penalty = max(0.0, -safety) * safety_penalty
            rank = float(score) - penalty
            prior = float(policy.get(m.uci(), -1e30)) if policy else 0.0
            c = Candidate(move=m, score=score, safety=safety, rank=rank,
                          prior=prior)
            _critique(board, c)
            scored.append(c)
        # Khi mọi tiêu chí bằng nhau, giữ nước mà policy ưu tiên (bản nháp).
        scored.sort(key=lambda c: (-c.rank, -c.score, -c.safety,
                                   -c.prior, c.move.uci()))

        best = scored[0]
        draft_note = ""
        if draft is not None:
            draft_c = next((c for c in scored if c.move == draft), None)
            if draft == best.move:
                draft_note = "Giữ bản nháp sau khi kiểm chứng."
            elif draft_c is None:
                draft_note = "Bản nháp bị loại khỏi vòng sâu."
            elif draft_c.safety <= -1.0:
                draft_note = (f"Bản nháp bị bắt lỗi: treo ~{abs(draft_c.safety):.1f} pawn; "
                              f"sửa thành {best.move.uci()}.")
            else:
                draft_note = (f"Bản nháp thua điểm sâu hơn; sửa thành {best.move.uci()}.")
        change = "" if previous_best == best.move else f" (đổi từ {previous_best.uci()})"
        text = (f"Vòng {round_no} (sâu {depth}): chọn {best.move.uci()} "
                f"{best.score:+d} cp, safety {best.safety:+.1f}{change}. {draft_note}")
        step = RefineStep(round_no=round_no, depth=depth, draft_move=draft,
                          best_move=best.move, best_score=best.score,
                          candidates=scored[:candidate_k], text=text)
        steps.append(step)
        trace.append(text)
        top_txt = " | ".join(
            f"{c.move.uci()} {c.score:+d}cp safe {c.safety:+.1f} ({c.note})"
            for c in scored[:3])
        trace.append("   Ứng viên: " + top_txt)
        if on_step:
            on_step(step)
        previous_best = best.move

        # Chọn pool cho vòng sau: top điểm + bản nháp + policy top (luôn giữ đa dạng)
        next_pool = [c.move for c in scored[:candidate_k]]
        for extra in [draft] + _policy_top(policy, legal, policy_k):
            if extra is not None and extra not in next_pool:
                next_pool.append(extra)
        pool = next_pool

    final = steps[-1]
    best_move = final.best_move
    score = final.best_score
    return RefineResult(best_move=best_move, score=score, nodes=searcher.nodes,
                        steps=steps, trace=trace, draft_move=draft)


def search_refine(board: chess.Board, policy: Optional[Dict[str, float]] = None,
                  max_depth: int = 4, qdepth: int = 4) -> RefineResult:
    return refine_search(board, policy=policy, max_depth=max_depth, qdepth=qdepth)
