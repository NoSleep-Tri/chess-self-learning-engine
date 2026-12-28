"""Tạo các ván tự chơi (self-play) để sinh dữ liệu huấn luyện."""

from __future__ import annotations

import random
from collections import defaultdict

import chess
import numpy as np

from chess_game import (board_to_input, cheap_terminal_value,
                        material_z, move_to_index, next_prev_planes)
from mcts import run_mcts


def _is_undo_own_move(board: chess.Board, move: chess.Move,
                      last_by_color: dict) -> bool:
    """Nước này có phải là hoàn tác nước trước đó của CHÍNH mình không?

    Kiểu `Bb2 -> Bc1 -> Bb2` (có 1 nước đối phương ở giữa) là nguyên nhân
    chính gây shuffle. Bỏ qua nếu có bắt quân hoặc chiếu.
    """
    last = last_by_color.get(board.turn)
    if last is None:
        return False
    if (move.from_square != last.to_square or
            move.to_square != last.from_square):
        return False
    if board.is_capture(move):
        return False
    board.push(move)
    gives_check = board.is_check()
    board.pop()
    return not gives_check


def _choose_move(board: chess.Board, moves, probs: np.ndarray,
                 seen: dict, config, last_by_color: dict | None = None,
                 seen_placement: dict | None = None,
                 seen_moves: dict | None = None) -> chess.Move:
    """Chọn nước theo phân phối MCTS nhưng tránh đi tới vị trí đã xuất hiện.

    Nếu lặp nước được xử lý bằng cách *kết thúc ván*, mọi example nhận z = 0
    và value head học "toàn bộ là hoà" — mất tín hiệu thắng/thua. Thay vào đó
    ta chỉ lọc nước gây lặp, ván tiếp tục cho đến chiếu hết / 50 nước / cap.
    """
    if not getattr(config, "avoid_repetition", True):
        return moves[int(np.random.choice(len(moves), p=probs))]

    order = np.argsort(-probs)          # nước tốt nhất trước
    acceptable = []
    for i in order:
        move = moves[i]
        board.push(move)
        key = board._transposition_key()  # quân + bên đi + nhập thành + en passant
        placement = board.board_fen()     # chỉ vị trí quân -> bắt chu trình 4 nước
        board.pop()
        is_undo = (last_by_color is not None and
                   _is_undo_own_move(board, move, last_by_color))
        # Cam di lai dung cap o from->to lan thu 3 tro di (shuttle kieu Bb2/Bc1).
        # Cho phep bat quan / chieu vi do la tien trinh that.
        shuttle = False
        if seen_moves is not None:
            key_move = (board.turn, move.from_square, move.to_square)
            if seen_moves.get(key_move, 0) >= 2 and not board.is_capture(move):
                board.push(move)
                check = board.is_check()
                board.pop()
                shuttle = not check
        in_cycle = (seen_placement is not None and
                    seen_placement.get(placement, 0) > 0)
        if seen.get(key, 0) == 0 and not is_undo and not in_cycle and not shuttle:
            acceptable.append(i)

    # LUQUAN TRONG: `acceptable` la danh sach an toan (khong lap, khong hoan tac).
    # Khi temperature thap, nhieu nuoc co p = 0. Khong duoc vi p = 0 ma loai
    # chung roi fallback ve nuoc bi cam -- chinh la nguyen nhan shuffle Bb2/Bc1.
    if acceptable:
        weighted = [i for i in acceptable if probs[i] > 0]
        if weighted:
            idxs = np.array(weighted)
            p = probs[idxs]
            total = p.sum()
            if total > 0:
                return moves[int(np.random.choice(idxs, p=p / total))]
        # Khong co nuoc an toan nao co xac suat > 0 -> lay nuoc an toan tot nhat
        return moves[int(acceptable[0])]

    # Khong con nuoc nao an toan -> moi di nuoc tot nhat (hiem)
    return moves[int(order[0])]


def _opening_board(config) -> chess.Board:
    """Thế cờ bắt đầu ván self-play: đi ngẫu nhiên `opening_random_plies` nước.

    Mọi ván đều xuất phát từ thế khởi điểm khiến dữ liệu trùng lặp và ít
    phân định thắng/thua. Đi ngẫu nhiên vài nước đầu (vẫn hợp lệ, không ghi
    example) tạo đa dạng thế cờ. Nếu vô tình vào thế kết thúc thì làm lại.
    """
    plies = int(getattr(config, "opening_random_plies", 0) or 0)
    no_progress = getattr(config, "no_progress_plies", 40)
    for _ in range(10):
        board = chess.Board()
        alive = True
        for _ in range(plies):
            if cheap_terminal_value(board, no_progress) is not None:
                alive = False
                break
            moves = list(board.legal_moves)
            if not moves:
                alive = False
                break
            board.push(random.choice(moves))
        if alive and cheap_terminal_value(board, no_progress) is None:
            return board
    return chess.Board()


def play_game(network, config, collect_positions: bool = False):
    """Một ván tự chơi từ vị trí xuất phát.

    Trả về (examples, info), mỗi example là (planes, policy_target, value_target).
    Value target đã quy đổi theo góc nhìn của bên đã đi nước đó.

    `collect_positions=True` -> trả thêm list (board, planes) song song với
    `examples`: các vị trí này sẽ được thầy Stockfish phân tích lại (teacher).
    """
    board = _opening_board(config)
    prev_planes = []
    examples = []
    positions = []
    move_number = 0
    seen = defaultdict(int)
    seen[board._transposition_key()] += 1
    seen_placement = defaultdict(int)
    seen_placement[board.board_fen()] += 1
    last_by_color = {chess.WHITE: None, chess.BLACK: None}
    seen_moves = defaultdict(int)
    ended_by_repetition = ended_by_cap = ended_by_fifty = False
    prev_root = None   # node root của lượt trước -> tái sử dụng cây MCTS
    # Lịch sử key tích luỹ cho MCTS (tránh copy/pop toàn bộ move_stack mỗi
    # nước): tập key các vị trí TRƯỚC root hiện tại.
    history_keys = None
    if getattr(config, "mcts_avoid_repetition", True):
        history_keys = set()
        if board.move_stack:
            _b = board.copy(stack=True)
            while _b.move_stack:
                _b.pop()
                history_keys.add(_b._transposition_key())

    while True:
        if move_number >= config.max_plies:
            ended_by_cap = True
            break
        if board.halfmove_clock >= getattr(config, "no_progress_plies", 60):
            ended_by_fifty = True
            break
        if cheap_terminal_value(board, getattr(config, "no_progress_plies", 60)) is not None:
            break
        if (getattr(config, "detect_repetition", True)
                and board.is_repetition(getattr(config, "repetition_count", 3))):
            ended_by_repetition = True
            break

        temperature = (config.temp_initial if move_number < config.temp_moves
                       else getattr(config, "temp_final", 0.0))
        result = run_mcts(
            board, prev_planes, network, config,
            temperature=temperature, add_noise=True,
            reuse_root=prev_root, history_keys=history_keys,
        )

        use_repetition = getattr(config, "use_repetition_plane", False)
        extended = getattr(config, "extended_state", False)
        planes = board_to_input(board, prev_planes, config.history,
                                use_repetition, extended)
        player_sign = 1 if board.turn == chess.WHITE else -1
        # Lưu kèm chỉ số mọi nước hợp lệ (masked CE khi train, khỏi phải
        # giải mã lại bàn từ planes; data người cũng dùng đúng định dạng này)
        legal_idx = np.asarray([move_to_index(m, board)
                                for m in board.legal_moves], dtype=np.int64)
        examples.append((planes, result.policy_target.copy(), player_sign,
                         legal_idx))
        if collect_positions:
            positions.append((board.copy(), planes))

        if not result.moves:
            break
        move = _choose_move(board, result.moves, result.move_probs, seen, config,
                            last_by_color, seen_placement, seen_moves)

        # Tree reuse: nước đi vừa chọn -> node con của root trở thành root
        # tiếp theo (giữ nguyên N/W/prior đã thăm ở lượt trước).
        prev_root = (result.root.children.get(move)
                     if result.root is not None else None)

        prev_planes = next_prev_planes(prev_planes, board, config.history,
                                       use_repetition, extended)
        mover = board.turn
        pos_key = board._transposition_key() if history_keys is not None else None
        board.push(move)
        if history_keys is not None:
            history_keys.add(pos_key)
        seen[board._transposition_key()] += 1
        seen_placement[board.board_fen()] += 1
        last_by_color[mover] = move
        seen_moves[(mover, move.from_square, move.to_square)] += 1
        move_number += 1

    value = cheap_terminal_value(board, getattr(config, "no_progress_plies", 60))
    mode = getattr(config, "truncated_label", "material")
    if value == -1.0:  # bên đang đi bị chiếu -> người kia thắng
        z = -1 if board.turn == chess.WHITE else 1
        reason = "CHECKMATE"
    elif ended_by_cap and mode == "material" and value is None:
        # Ván chạm max_plies mà chưa kết thúc thật: trước đây BỎ toàn bộ dữ
        # liệu ván này (82% số ván!) nên value head chỉ thấy nhãn ±1 -> "lúc
        # nào cũng chấm mình thắng". Nay chấm theo quân lực: cân bằng -> 0,
        # hơn thua rõ -> ±(0..1). Vẫn là dữ liệu tự sinh từ self-play.
        z = material_z(board)
        reason = "MAX_PLIES"
    else:
        z = 0
        reason = ("REPETITION" if ended_by_repetition else
                  "NO_PROGRESS" if ended_by_fifty else
                  "MAX_PLIES" if ended_by_cap else "DRAW")

    if ended_by_cap and mode == "discard":
        training = []  # hành vi cũ (discard_truncated): bỏ dữ liệu ván cắt
    else:
        training = [(planes, policy, sign * z, legal)
                    for planes, policy, sign, legal in examples]
    info = {"plies": move_number, "result": z, "reason": reason}
    if collect_positions:
        return training, info, positions
    return training, info
