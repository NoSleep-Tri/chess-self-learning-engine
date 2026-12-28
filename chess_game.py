"""Biểu diễn bàn cờ và mã hoá nước đi.

Không dùng bất kỳ dataset hay "bài giảng" nào ở đây. `python-chess` chỉ là
bộ luật (sinh nước hợp lệ, xác định thắng/thua) — coi như luật chơi, không
phải dữ liệu huấn luyện. Engine tự học hoàn toàn từ self-play.

Encoding tuân theo cách của AlphaZero:
  - Input: 14 kênh cho mỗi vị trí trong lịch sử (H vị trí).
  - Policy: 8 * 8 * 73 = 4672 chỉ số.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import chess
import numpy as np

# 14 kênh cơ bản: [6 quân mình, 6 quân đối phương, lặp lại, halfmove clock]
BASE_PLANES = 14
# Thêm 6 kênh khi extended_state=True: 4 quyền nhập thành + 1 ô en passant
# + 1 kênh side-to-move (dùng khi kênh 12 đang chứa repetition)
EXTRA_PLANES = 6
NUM_PLANES = BASE_PLANES + EXTRA_PLANES  # 20
POLICY_SIZE = 8 * 8 * 73  # 4672


def planes_count(extended: bool = False) -> int:
    """Số kênh input cho một vị trí."""
    return NUM_PLANES if extended else BASE_PLANES

PIECE_TYPES = [
    chess.PAWN, chess.KNIGHT, chess.BISHOP,
    chess.ROOK, chess.QUEEN, chess.KING,
]

# 8 hướng cho nước kiểu hậu: (delta_file, delta_rank)
DIRECTIONS = [
    (0, 1), (0, -1), (1, 0), (-1, 0),
    (1, 1), (1, -1), (-1, 1), (-1, -1),
]
# 8 hướng nước mã
KNIGHT_DELTAS = [
    (1, 2), (2, 1), (-1, 2), (-2, 1),
    (1, -2), (2, -1), (-1, -2), (-2, -1),
]
UNDERPROMO_PIECES = [chess.ROOK, chess.BISHOP, chess.KNIGHT]


# ---------------------------------------------------------------------------
# Input: board -> planes
# ---------------------------------------------------------------------------
def encode_board(board: chess.Board, use_repetition: bool = False,
                 extended: bool = False) -> np.ndarray:
    """Một vị trí -> mảng (K, 8, 8), luôn theo góc nhìn của bên đang đi.

    `extended=True` thêm 4 kênh quyền nhập thành và 1 kênh ô en passant.
    Nếu không, với history=1 mạng không thể biết các thông tin luật này.

    Tối ưu tốc độ (hot path MCTS ~128 lần/nước): duyệt `piece_map()` MỘT
    lần thay vì 12 lần `board.pieces()` + 2 lần square_rank/file mỗi quân.
    Ô cờ python-chess = rank*8+file nên ghi thẳng vào view phẳng (K, 64).
    """
    k = planes_count(extended)
    planes = np.zeros((k, 8, 8), dtype=np.float32)
    flat = planes.reshape(k, 64)
    turn = board.turn
    occ = board.occupied_co
    pieces = (0, board.pawns, board.knights, board.bishops,
              board.rooks, board.queens, board.kings)
    # Duyệt bitboard từng loại quân (32 quân tổng): nhanh hơn nhiều so với
    # piece_map() quét 64 ô + tạo object Piece, và hơn board.pieces() ×12.
    for pt in range(1, 7):
        plane_own = pt - 1
        bb = pieces[pt] & occ[turn]
        while bb:
            lsb = bb & -bb
            flat[plane_own, lsb.bit_length() - 1] = 1.0
            bb -= lsb
        bb = pieces[pt] & occ[not turn]
        plane_opp = plane_own + 6
        while bb:
            lsb = bb & -bb
            flat[plane_opp, lsb.bit_length() - 1] = 1.0
            bb -= lsb

    # Kênh 12: repetition nếu bật; nếu không thì chứa side-to-move.
    if use_repetition:
        flat[12].fill(1.0 if board.is_repetition(2) else 0.0)
    else:
        flat[12].fill(1.0 if turn == chess.WHITE else 0.0)
    # Kênh 13: quãng thời gian depuis nước bắt/quân (chu hoá)
    flat[13].fill(min(board.halfmove_clock / 100.0, 1.0))

    if extended:
        flat[14].fill(float(board.has_kingside_castling_rights(chess.WHITE)))
        flat[15].fill(float(board.has_queenside_castling_rights(chess.WHITE)))
        flat[16].fill(float(board.has_kingside_castling_rights(chess.BLACK)))
        flat[17].fill(float(board.has_queenside_castling_rights(chess.BLACK)))
        if board.ep_square is not None:
            flat[18, board.ep_square] = 1.0
        flat[19].fill(1.0 if turn == chess.WHITE else 0.0)
    return planes


def board_to_input(board: chess.Board, prev_planes: List[np.ndarray],
                   history: int, use_repetition: bool = False,
                   extended: bool = False) -> np.ndarray:
    """Gồm `history` vị trí gần nhất -> (history*K, 8, 8)."""
    if history <= 1:
        # Fast path (mặc định history=1): không concat/copy gì thêm.
        return encode_board(board, use_repetition, extended)
    current = encode_board(board, use_repetition, extended)
    seq = prev_planes + [current]
    seq = seq[-history:]
    return np.concatenate(seq, axis=0)


def next_prev_planes(prev_planes: List[np.ndarray], board: chess.Board,
                     history: int, use_repetition: bool = False,
                     extended: bool = False) -> List[np.ndarray]:
    """Tính danh sách plane lịch sử cho node con (sau khi đi nước từ board)."""
    if history <= 1:
        return []
    return (prev_planes + [encode_board(board, use_repetition, extended)])[-(history - 1):]


# ---------------------------------------------------------------------------
# Policy: move <-> index
# ---------------------------------------------------------------------------
# Bảng tra nhanh delta (df, dr) -> chỉ số plane: chỉ phụ thuộc df/dr, KHÔNG
# phụ thuộc bàn cờ. Xây 1 lần lúc import; thay cho DIRECTIONS.index() /
# KNIGHT_DELTAS.index() + square_file/rank + piece_type_at mỗi lần gọi
# (move_to_index là hotpath ~300k lần mỗi ván self-play).
_DELTA_PLANE = [None] * 225          # index = (df + 7) * 15 + (dr + 7)
for _df in range(-7, 8):
    for _dr in range(-7, 8):
        if _df == 0 and _dr == 0:
            continue
        if (abs(_df), abs(_dr)) in ((1, 2), (2, 1)):
            _p = 56 + KNIGHT_DELTAS.index((_df, _dr))
        else:
            _sdf = (_df > 0) - (_df < 0)     # = _sign(), định nghĩa ở dòng 280
            _sdr = (_dr > 0) - (_dr < 0)
            _p = (DIRECTIONS.index((_sdf, _sdr)) * 7
                  + max(abs(_df), abs(_dr)) - 1)
        _DELTA_PLANE[(_df + 7) * 15 + (_dr + 7)] = _p
del _df, _dr, _p


def move_to_index(move: chess.Move, board: chess.Board) -> int:
    """Ánh xạ một nước hợp lệ tới chỉ số [0, 4672).

    `board` CHỈ dùng cho phong cấp dưới (hướng tùy bên đi). Nước thường +
    phong cấp hậu chỉ phụ thuộc (from_square, df, dr) -> tra _DELTA_PLANE
    trực tiếp: bỏ piece_type_at/color_at + 2 lần .index() tuple mỗi gọi
    (~3× nhanh hơn bản gốc trên hotpath).
    """
    from_sq = move.from_square
    promo = move.promotion
    if promo is not None and promo != chess.QUEEN:
        # Phong cấp dưới (rook / bishop / knight) — hiếm, giữ logic gốc
        f = from_sq & 7
        tf, tr = move.to_square & 7, move.to_square >> 3
        df = tf - f
        color = board.color_at(from_sq)
        if color == chess.WHITE:
            udir = {0: 1, 1: 2, -1: 0}[df]
        else:
            udir = {0: 1, -1: 2, 1: 0}[df]
        pidx = UNDERPROMO_PIECES.index(promo)
        plane = 64 + udir * 3 + pidx
    else:
        df = (move.to_square & 7) - (from_sq & 7)
        dr = (move.to_square >> 3) - (from_sq >> 3)
        plane = _DELTA_PLANE[(df + 7) * 15 + (dr + 7)]

    assert 0 <= plane < 73, (move.uci(), plane)
    return from_sq * 73 + plane


def index_to_move(index: int, board: chess.Board) -> Optional[chess.Move]:
    """Giải mã chỉ số thành nước hợp lệ, hoặc None nếu nước đó không hợp lệ."""
    from_sq, plane = divmod(index, 73)
    if board.piece_type_at(from_sq) is None:
        return None
    f, r = chess.square_file(from_sq), chess.square_rank(from_sq)
    piece = board.piece_type_at(from_sq)
    color = board.color_at(from_sq)

    if plane < 56:  # nước kiểu hậu
        d_idx, dist = divmod(plane, 7)
        dist += 1
        df, dr = DIRECTIONS[d_idx]
        tf, tr = f + df * dist, r + dr * dist
        promo = None
        if piece == chess.PAWN and 0 <= tf < 8 and (
            (color == chess.WHITE and tr == 7) or
            (color == chess.BLACK and tr == 0)
        ):
            promo = chess.QUEEN
    elif plane < 64:  # nước mã
        df, dr = KNIGHT_DELTAS[plane - 56]
        tf, tr = f + df, r + dr
        promo = None
    else:  # phong cấp dưới
        if piece != chess.PAWN:
            return None
        udir, pidx = divmod(plane - 64, 3)
        promo = UNDERPROMO_PIECES[pidx]
        if udir == 0:
            df = -1 if color == chess.WHITE else 1
        elif udir == 2:
            df = 1 if color == chess.WHITE else -1
        else:
            df = 0
        dr = 1 if color == chess.WHITE else -1
        tf, tr = f + df, r + dr

    if not (0 <= tf < 8 and 0 <= tr < 8):
        return None
    move = chess.Move(from_sq, chess.square(tf, tr), promotion=promo)
    return move if move in board.legal_moves else None


def legal_moves_indices(board: chess.Board) -> Tuple[List[chess.Move], List[int]]:
    """(nước hợp lệ, chỉ số policy) — KHÔNG cấp phát mask 4672.

    Hot path MCTS: trước đây legal_policy_mask zeros(4672) + masked_softmax
    chạy exp trên cả 4672 mỗi node (~128 node/nước) dù chỉ ~30 nước hợp lệ.
    """
    moves = list(board.legal_moves)
    indices = [move_to_index(move, board) for move in moves]
    return moves, indices


def legal_policy_mask(board: chess.Board) -> Tuple[List[chess.Move], np.ndarray, List[int]]:
    """Trả về (nước hợp lệ, mask 4672, chỉ số từng nước).

    Giữ API cũ cho test/call-site; MCTS dùng legal_moves_indices +
    softmax_indices để tránh mảng 4672.
    """
    moves, indices = legal_moves_indices(board)
    mask = np.zeros(POLICY_SIZE, dtype=np.float32)
    for i in indices:
        mask[i] = 1.0
    return moves, mask, indices


def softmax_indices(logits: np.ndarray, indices: List[int]) -> np.ndarray:
    """Softmax CHỈ trên các chỉ số nước hợp lệ (thay masked_softmax 4672)."""
    if not indices:
        return np.zeros(0, dtype=np.float32)
    l = logits[indices]
    m = l.max()
    exps = np.exp(l - m)
    total = exps.sum()
    if total <= 0:
        return np.full(len(indices), 1.0 / len(indices), dtype=np.float32)
    return exps / total


def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Softmax với các nước không hợp lệ bị chặn (logit = -inf)."""
    masked = np.where(mask > 0, logits, -1e9)
    masked = masked - masked.max()
    exps = np.exp(masked)
    total = exps.sum()
    if total <= 0:
        return np.where(mask > 0, 1.0 / max(mask.sum(), 1), 0.0)
    return exps / total


def board_from_planes(planes: np.ndarray, extended: bool = True,
                      history: int = 1) -> Optional[chess.Board]:
    """Dựng lại `chess.Board` từ planes (chỉ cần để suy ra nước hợp lệ).

    Chỉ hỗ trợ extended_state=True (có kênh side-to-move 19 + nhập thành
    14-17 + en passant 18). Các trường không ảnh hưởng tập nước hợp lệ
    (halfmove clock, repetition) được bỏ qua. Lịch sử nhiều vị trí: chỉ
    lấy khối K kênh CUỐI (vị trí hiện tại).
    """
    if not extended:
        return None
    k = planes_count(True)
    arr = np.asarray(planes, dtype=np.float32)
    cur = arr[-k:].reshape(k, 64)
    board = chess.Board(None)
    white_turn = bool(cur[19, 0] > 0.5)
    board.turn = chess.WHITE if white_turn else chess.BLACK
    own_color = board.turn
    opp_color = not own_color
    for pi, pt in enumerate(PIECE_TYPES):
        for sq in np.flatnonzero(cur[pi] > 0.5):
            board.set_piece_at(int(sq), chess.Piece(pt, own_color))
        for sq in np.flatnonzero(cur[pi + 6] > 0.5):
            board.set_piece_at(int(sq), chess.Piece(pt, opp_color))
    rights = 0
    if cur[14, 0] > 0.5:
        rights |= chess.BB_H1
    if cur[15, 0] > 0.5:
        rights |= chess.BB_A1
    if cur[16, 0] > 0.5:
        rights |= chess.BB_H8
    if cur[17, 0] > 0.5:
        rights |= chess.BB_A8
    board.castling_rights = rights
    if np.any(cur[18] > 0.5):
        board.ep_square = int(np.argmax(cur[18]))
    return board


def legal_indices_from_planes(planes: np.ndarray, extended: bool = True,
                              history: int = 1) -> Optional[np.ndarray]:
    """Chỉ số policy của mọi nước hợp lệ suy từ planes; None nếu không hỗ trợ."""
    try:
        board = board_from_planes(planes, extended, history)
        if board is None:
            return None
        _, indices = legal_moves_indices(board)
        return np.asarray(indices, dtype=np.int64)
    except Exception:
        return None


def cheap_terminal_value(board: chess.Board, no_progress: int = 100) -> Optional[float]:
    """Giá trị kết quả rẻ từ góc nhìn bên đang đi; None nếu chưa kết thúc.

    `board.outcome()` quét toàn bộ lịch sử để kiểm tra lặp 5 lần -> rất chậm
    khi gọi hàng ngàn lần trong MCTS. Ở đây chỉ kiểm tra chiếu / pat / thiếu
    quân (đủ để self-play kết thúc ván).
    """
    if board.is_checkmate():
        return -1.0  # bên đang đi bị chiếu -> thua
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0
    if board.halfmove_clock >= no_progress:  # luật 50 nước / không tiến triển
        return 0.0
    return None


PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                chess.ROOK: 5, chess.QUEEN: 9}


def material_z(board: chess.Board) -> float:
    """Nhãn value cho ván không phân định được (chạm `max_plies`).

    Thay vì *bỏ* ván này (82% dữ liệu bị mất, value head chỉ thấy ±1 nên
    "lúc nào cũng chấm mình thắng"), chấm theo quân lực đang có trên bàn:

    - hai bên cân bằng -> z = 0 (hoà thật, không phải hoà giả)
    - hơn 1 quân tượng/mã -> ±0.5, hơn 6 quân trở lên -> ±1 (chặn)

    z theo góc nhìn Trắng (cùng quy ước với kết quả ván). Đây vẫn là dữ
    liệu tự sinh từ self-play, không dùng kết quả ván ngoài.
    """
    diff = 0
    for pt, val in PIECE_VALUES.items():
        diff += val * (len(board.pieces(pt, chess.WHITE)) -
                       len(board.pieces(pt, chess.BLACK)))
    return max(-1.0, min(1.0, diff / 6.0))


def game_result_value(board: chess.Board) -> Optional[float]:
    """Phiên bản đầy đủ (có lặp nước), dùng ở nơi không nhạy tốc độ."""
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == board.turn else -1.0


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)
