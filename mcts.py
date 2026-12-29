"""Monte Carlo Tree Search với PUCT, dẫn dắt bởi mạng neural.

Mỗi node lưu: prior P, số lượt thăm N, tổng giá trị W (theo góc nhìn của
bên đang đi tại node đó). Giá trị Q = W / N.

Công thức chọn (PUCT):
    score(s, a) = -Q(child) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(child))
Dấu `-` vì Q(child) là giá trị của đối phương; từ góc nhìn node hiện tại
phải đảo dấu. Backup thì đảo dấu giá trị sau mỗi cấp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import chess
import numpy as np

from material_reason import best_capture_fast, move_safety
from chess_game import (
    PIECE_VALUES,
    POLICY_SIZE,
    board_to_input,
    cheap_terminal_value,
    legal_policy_mask,
    masked_softmax,
    move_to_index,
    next_prev_planes,
    softmax_indices,
)


# Điểm "chiếu hết" trong MCTS: bất kỳ mate nào (kể cả mate xa) cũng phải
# lớn hơn giá trị mạng (~±0.9) -> đảm bảo engine chọn đường ép mate khi tìm
# thấy; trừ dần 1 mỗi ply khi backup -> mate gần được ưu tiên hơn mate xa
# (mate-in-1 = 999 > mate-in-3 = 997 > ... > mọi giá trị thường).
MATE_SCORE_BASE = 1000.0


def _endgame_shaping(board: chess.Board) -> float:
    """Thưởng nhỏ cho tiến trình 'chốt' thế thắng lớn (góc nhìn bên đang đi).

    Vấn đề thực tế: value head chấm mọi thế hơn quân nặng đều ≈ +0.7..0.9
    (bão hoà), MCTS 128-1024 sims không đủ sâu để tự tìm chiếu hết KQK/KRK
    -> engine đi lang thang tới CAP/MAX_PLIES (đo trên brain_latest: KQK 128
    sims không mate nổi trong 100 ply). Shaping chỉ bật khi:
      - bên đi hơn ≥ 5 điểm quân (không tính vua),
      - bên đi có Hậu/Xe, đối phương KHÔNG còn Hậu/Xe (thế chốt cơ bản).
    Khi đó cộng tối đa ~0.18: ép vua đối phương ra biên + kéo vua mình lại
    gần. Đủ để phá thế bằng nhau của value head mà không làm lệch khai cuộc
    hay thế đang cân bằng (trả 0.0).

    LƯU Ý: bench 64 sims (KQK/KQK2/KRK x 3 seed) cho thấy chỉ mate_distance +
    tree repetition đã 7/9 mate; bật shaping còn 6/9 -> giữ OPT-IN, mặc định
    TẮT (mcts_endgame_shaping=False). Chưa chứng minh có lợi.
    """
    stm = board.turn
    opp = not stm
    # Bên đi phải có Hậu/Xe; đối phương không còn Hậu/Xe
    if (len(board.pieces(chess.QUEEN, stm)) + len(board.pieces(chess.ROOK, stm))) == 0:
        return 0.0
    if (len(board.pieces(chess.QUEEN, opp)) + len(board.pieces(chess.ROOK, opp))) > 0:
        return 0.0
    diff = 0
    for pt, val in PIECE_VALUES.items():
        diff += val * (len(board.pieces(pt, stm)) - len(board.pieces(pt, opp)))
    if diff < 5:
        return 0.0
    ek = board.king(opp)
    ok = board.king(stm)
    if ek is None or ok is None:
        return 0.0
    ek_f, ek_r = chess.square_file(ek), chess.square_rank(ek)
    edge = min(ek_f, 7 - ek_f, ek_r, 7 - ek_r)  # 0 = biên, 3 = trung tâm
    ok_f, ok_r = chess.square_file(ok), chess.square_rank(ok)
    kd = max(abs(ok_f - ek_f), abs(ok_r - ek_r))
    drive = (3.0 - edge) / 3.0                 # 0..1: ép vua ra biên
    approach = max(0.0, 1.0 - max(0, kd - 2) / 5.0)  # 1 khi vua ≤2 ô
    return 0.10 * drive + 0.08 * approach


class Node:
    __slots__ = ("_board", "prev_planes", "parent", "prior", "move",
                 "children", "W", "N", "_terminal", "terminal_value",
                 "no_progress", "_key", "history_keys", "check_rep",
                 "_legal", "_indices", "_mg_done")

    def __init__(self, board: Optional[chess.Board],
                 prev_planes: List[np.ndarray],
                 parent: Optional["Node"] = None, prior: float = 0.0,
                 move: Optional[chess.Move] = None, no_progress: int = 100,
                 check_rep: bool = False):
        # board = None với node con: chỉ materialise khi THẬT SỰ được thăm
        # (96% node con không bao giờ được chọn -> tiết kiệm ~470k Board.copy
        # mỗi ván; profil đo 74% thời gian self-play nằm ở Board.copy).
        self._board = board
        self.prev_planes = prev_planes
        self.parent = parent
        self.prior = prior
        self.move = move
        self.children: Dict[chess.Move, Node] = {}
        self.W = 0.0
        self.N = 0
        self._terminal = None          # tính lazy: outcome() rất tốn CPU
        self.terminal_value = None
        self.no_progress = no_progress
        # Phát hiện lặp nước TRONG cây (và với lịch sử ván thật ở root):
        # bàn cờ trong cây copy stack=False nên không có lịch sử; thay vào đó
        # so key với các node tổ tiên + root.history_keys. Lặp -> coi là hoà
        # (0.0) thay vì để mạng chấm +0.9 và tiêu hết sims vào nước lặp.
        self._key = None
        self.history_keys = None       # chỉ root dùng (frozenset key trước root)
        self.check_rep = check_rep
        # Cache nước hợp lệ (list[Move]) + chỉ số policy, tính MỘT lần/node:
        # trước đây cheap_terminal_value (is_stalemate -> sinh nước) và
        # legal_policy_mask sinh nước lần 2 -> gấp đôi chi phí python-chess.
        self._legal = None
        self._indices = None
        self._mg_done = False          # da ap material_guard (chi root 1 lan)

    @property
    def board(self) -> chess.Board:
        """Bàn cờ của node — tính một lần khi được thăm đầu tiên.

        `stack=False`: MCTS không cần move-stack (is_repetition/chess960
        chỉ chạy trên bàn cờ thật ở play_game) -> bỏ sao chép stack, nhanh
        ~2× và giảm RAM.
        """
        if self._board is None:
            b = self.parent.board.copy(stack=False)
            b.push(self.move)
            self._board = b
        return self._board

    @property
    def key(self):
        if self._key is None:
            self._key = self.board._transposition_key()
        return self._key

    @property
    def terminal(self) -> bool:
        if self._terminal is None:
            value = cheap_terminal_value(self.board, self.no_progress)
            if value is None and self.check_rep:
                key = self.key
                anc = self.parent
                while anc is not None:
                    if anc.key == key:
                        value = 0.0      # lặp vị trí tổ tiên trong cây -> hoà
                        break
                    if anc.parent is None and anc.history_keys:
                        if key in anc.history_keys:
                            value = 0.0  # lặp vị trí đã có trước root -> hoà
                            break
                    anc = anc.parent
            self._terminal = value is not None
            self.terminal_value = value
        return self._terminal

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N > 0 else 0.0


@dataclass
class MCTSResult:
    policy_target: np.ndarray      # (4672,) phân phối số lượt thăm ở root
    root_value: float              # giá trị ước lượng tại root
    moves: List[chess.Move]
    move_probs: np.ndarray         # xác suất chọn nước (đã áp temperature)
    root: Optional[Node] = None    # node root -> caller có thể tái sử dụng


def _prepare_node(node: Node, no_progress: int, check_rep: bool) -> None:
    """Tính terminal + danh sách nước hợp lệ MỘT lần cho node lá.

    Gộp cheap_terminal_value (is_checkmate/is_stalemate/is_insufficient...) và
    legal_policy_mask (list(board.legal_moves)): trước đây mỗi node lá gọi
    sinh nước 2 lần (is_stalemate dùng any(generate_legal_moves()) rồi
    legal_policy_mask sinh lại toàn bộ). Ở đây sinh đúng 1 lần, cache vào
    node._legal để expansion dùng lại, chỉ tính chỉ số policy khi cần NN.
    """
    if node._legal is not None:
        return
    board = node.board
    moves = list(board.legal_moves)
    node._legal = moves
    node._indices = None
    if not moves:
        val = -1.0 if board.is_check() else 0.0
    elif board.halfmove_clock >= no_progress or board.is_insufficient_material():
        val = 0.0
    else:
        val = None
        if check_rep:
            key = node.key
            anc = node.parent
            while anc is not None:
                if anc.key == key:
                    val = 0.0      # lặp vị trí tổ tiên trong cây -> hoà
                    break
                if anc.parent is None and anc.history_keys:
                    if key in anc.history_keys:
                        val = 0.0  # lặp vị trí đã có trước root -> hoà
                        break
                anc = anc.parent
    node._terminal = val is not None
    node.terminal_value = val


def _select_child(node: Node, cpuct: float) -> Node:
    sqrt_n = math.sqrt(node.N)
    cp = cpuct * sqrt_n
    best, best_score = None, -1e18
    for child in node.children.values():
        n = child.N
        # inline Q = W/N: property Q bị gọi ~2M lần mỗi ván (0.8s profiling)
        q = -child.W / n if n else 0.0
        score = q + cp * child.prior / (1.0 + n)
        if score > best_score:
            best_score, best = score, child
    return best


def _backup(node: Optional[Node], value: float,
            mate: bool = False) -> None:
    """value là giá trị từ góc nhìn của `node`; đảo dấu khi đi lên.

    `mate=True`: giá trị chiếu hết (bắt đầu từ ±MATE_SCORE_BASE ở node kết
    thúc); mỗi bước lên gần root giảm biên độ 1 -> root nhận ±(BASE - dist):
    mate-in-1 (999) > mate-in-3 (997) > ... > mọi giá trị mạng (~±0.9).
    """
    while node is not None:
        node.W += value
        node.N += 1
        value = -value
        if mate:
            value -= 1.0 if value > 0 else -1.0
        node = node.parent


def _blend_root_noise(root: Node, config) -> None:
    """Thêm Dirichlet noise vào prior của root ĐÃ có children (dùng khi tree
    reuse: root được mở rộng từ lượt trước nên khối `if node is root` bên
    trong vòng lặp không chạy nữa)."""
    children = list(root.children.values())
    if not children:
        return
    noise = np.random.dirichlet(
        np.full(len(children), config.dirichlet_alpha))
    eps = float(config.dirichlet_epsilon)
    for child, n in zip(children, noise):
        child.prior = (1.0 - eps) * child.prior + eps * float(n)


def _shape_material_prior(board, moves, probs, beta, pos_scale=1.0):
    """Chinh prior theo SEE safety: treo quan bi ha manh, giu quan duoc nang."""
    saf = np.array([move_safety(board, mv, 4) for mv in moves], dtype=np.float64)
    saf = np.clip(saf, -12.0, 6.0)
    if pos_scale != 1.0:
        saf = np.where(saf > 0.0, saf * pos_scale, saf)
    logp = np.log(np.maximum(probs, 1e-12)) + beta * saf
    logp -= logp.max()
    mp = np.exp(logp)
    tot = mp.sum()
    return mp / tot if tot > 0 else probs


def _apply_capture_bonus(v: float, gain: int, scale: float) -> float:
    """Leaf quiescence: cong gia tri quan an duoc (SEE) vao value side-to-move.

    Value head hoc theo tanh(cp/400) => 1 pawn = 100cp ~ +0.25 logit. Tinh
    trong khong gian logit de khong vuot [-1, 1] va nhat quan voi thang gia
    tri cua mang.
    """
    if gain <= 0 or scale <= 0:
        return v
    v = max(-0.985, min(0.985, float(v)))
    logit = math.atanh(v) + 0.25 * float(scale) * min(int(gain), 12)
    return math.tanh(logit)


def run_mcts(root_board: chess.Board, root_prev_planes: List[np.ndarray],
             network, config, temperature: float = 1.0,
             add_noise: bool = False,
             reuse_root: Optional[Node] = None,
             history_keys=None) -> MCTSResult:
    """Tìm kiếm MCTS.

    `reuse_root`: node root của LƯỢT TRƯỚC (đã đi đúng nước được chọn).
    Tái sử dụng cây con đã mở rộng + số lượt thăm cũ -> 100 lượt mô phỏng
    MỚI cộng với thông tin cũ = suy luận sâu hơn hẳn so với xây cây từ đầu
    (mỗi nước trước đây都要 xây lại ~hundreds node). Đây là提升 chất lượng
    MIỄN PHÍ: dữ liệu self-play tốt hơn (ít treo hậu hơn) mà không tốn thêm
    thời gian — ngược lại còn nhanh hơn vì ít node phải mở rộng mới.
    """
    history = config.history
    cpuct = float(config.cpuct)
    no_progress = getattr(config, "no_progress_plies", 60)
    use_repetition = getattr(config, "use_repetition_plane", False)
    extended = getattr(config, "extended_state", False)
    check_rep = bool(getattr(config, "mcts_avoid_repetition", True))
    mate_dist = bool(getattr(config, "mcts_mate_distance", True))
    shaping = bool(getattr(config, "mcts_endgame_shaping", True))
    material_guard = bool(getattr(config, "material_guard", False))
    mg_beta = float(getattr(config, "material_guard_beta", 0.6))
    mg_pos = float(getattr(config, "material_guard_pos_scale", 1.0))
    mat_quiescence = bool(getattr(config, "material_quiescence", False))
    mq_scale = float(getattr(config, "material_quiescence_scale", 0.7))
    mq_depth = int(getattr(config, "material_quiescence_depth", 4))

    # Key các vị trí TRƯỚC root (lịch sử ván thật) -> phát hiện nước quay lại
    # vị trí cũ trong cây. Caller (self_play) có thể truyền set tích luỹ để
    # khỏi copy/pop O(số ply) mỗi nước; nếu không có thì tính như cũ.
    if history_keys is None and check_rep:
        try:
            if root_board.move_stack:
                _b = root_board.copy(stack=True)
                _keys = set()
                while _b.move_stack:
                    _b.pop()
                    _keys.add(_b._transposition_key())
                history_keys = frozenset(_keys)
        except Exception:
            history_keys = None

    # ---- Tree reuse: nhận lại cây con đã có ----
    root = reuse_root
    if root is not None:
        # Materialise board TRONG khi parent chain còn nguyên (property
        # board() cần parent để copy), rồi tách khỏi cây cũ để:
        #   (a) _backup không ghi stats vào các node ancestors cũ,
        #   (b) cả cây ancestor + siblings không còn tham chiếu -> GC dọn.
        _ = root.board
        root.parent = None
        if root.terminal:
            root = None  # ván đã kết thúc -> không reuse, dựng lại bình thường
    if root is None:
        root = Node(root_board, root_prev_planes, no_progress=no_progress,
                    check_rep=check_rep)
    else:
        root.check_rep = check_rep
    root.history_keys = history_keys
    if material_guard and root.children and not root._mg_done:
        _moves = list(root.children.keys())
        _probs = np.array([root.children[m].prior for m in _moves], dtype=np.float64)
        _probs = _shape_material_prior(root.board, _moves, _probs, mg_beta, mg_pos)
        for _m, _p in zip(_moves, _probs):
            root.children[_m].prior = float(_p)
        root._mg_done = True
    if add_noise and root.children:
        # root đã được mở rộng từ lượt trước -> blend noise vào prior cũ
        _blend_root_noise(root, config)

    batch_size = max(1, int(getattr(config, "mcts_batch", 1)))
    sims_done = 0
    planes_buf = None
    while sims_done < config.num_simulations:
        # 1) Selection: đi xuống đến node chưa mở rộng, gom K node lá.
        #    Node đã chọn nhưng CHƯA mở rộng bị gắn "virtual loss" tạm thời
        #    (W += 1, N += 1 -> Q cao bất thường -> lượt chọn sau né sang
        #    nhánh khác). Nhờ vậy lô đầy K node THẬT sự thay vì flush từng
        #    cái một (node chờ N=0 bị chọn lại hoài -> mất hết lợi thế batch).
        #    Virtual loss được gỡ sạch trước khi backup -> số liệu cuối cùng
        #    y như tuần tự.
        pending: Dict[int, Node] = {}
        paths: List[List[Node]] = []     # đường đi root -> node chờ (virtual loss)
        attempts = 0
        max_attempts = batch_size * 4
        while sims_done < config.num_simulations and attempts < max_attempts:
            attempts += 1
            node = root
            path = [root]
            while node.children:      # node có children -> không terminal
                node = _select_child(node, cpuct)
                path.append(node)
            key = id(node)
            if key in pending:
                # Đã chọn hết frontier hiện có (hoặc root mới) -> flush batch
                # ngay thay vì quay selection hàng trăm lần vô ích.
                break
            pending[key] = node
            paths.append(path)
            # Virtual loss lan truyền cả đường đi (root -> leaf): W += 1,
            # N += 1 -> Q = -W/N giảm -> các lượt chọn sau trong cùng batch
            # né node chờ VÀ né luôn tổ tiên đang dồn quá nhiều node chờ.
            # (Trước đây chỉ gắn ở leaf + vòng lặp chọn lại -> batch 48/64
            #  kẹt dưới 1 nhánh root, quay selection hàng nghìn lần.)
            for p in path:
                p.W += 1.0
                p.N += 1
            sims_done += 1
            if len(pending) >= batch_size:
                break

        # Gỡ virtual loss TRƯỚC khi đọc/ghi bất kỳ thống kê nào
        for path in paths:
            for p in path:
                p.W -= 1.0
                p.N -= 1

        # 2) Evaluation + expansion: 1 lượt forward cho cả lô node cần NN
        for n in pending.values():
            _prepare_node(n, no_progress, check_rep)
        need = [n for n in pending.values() if not n._terminal]
        values: Dict[int, float] = {
            id(n): n.terminal_value for n in pending.values() if n._terminal
        }
        if need:
            # prealloc (tái sử dụng buffer qua các batch) thay np.stack
            p0 = board_to_input(need[0].board, need[0].prev_planes, history,
                                use_repetition, extended)
            k = len(need)
            if (planes_buf is None or planes_buf.shape[0] < k
                    or planes_buf.shape[1:] != p0.shape):
                planes_buf = np.empty((max(batch_size, k),) + p0.shape,
                                      dtype=np.float32)
            planes = planes_buf[:k]
            planes[0] = p0
            for i in range(1, k):
                ni = need[i]
                planes[i] = board_to_input(ni.board, ni.prev_planes, history,
                                           use_repetition, extended)
            logits_b, vals_b = network.predict_batch(planes)
            for i, n in enumerate(need):
                v = float(vals_b[i])
                if shaping:
                    v += _endgame_shaping(n.board)
                if mat_quiescence and not n._terminal:
                    _g, _ = best_capture_fast(n.board, mq_depth)
                    if _g > 0:
                        v = _apply_capture_bonus(v, _g, mq_scale)
                values[id(n)] = v
                logits = logits_b[i]
                moves = n._legal
                indices = n._indices
                if indices is None:
                    indices = [move_to_index(mv, n.board) for mv in moves]
                    n._indices = indices
                move_probs = softmax_indices(logits, indices)
                if material_guard and n is root and not n._mg_done and moves:
                    move_probs = _shape_material_prior(
                        n.board, moves, move_probs, mg_beta, mg_pos)
                    n._mg_done = True

                # Dirichlet noise chỉ thêm ở root để tăng khám phá
                if n is root and add_noise and moves:
                    noise = np.random.dirichlet(
                        np.full(len(moves), config.dirichlet_alpha)
                    )
                    move_probs = ((1 - config.dirichlet_epsilon) * move_probs
                                  + config.dirichlet_epsilon * noise)

                child_prev = next_prev_planes(n.prev_planes, n.board, history,
                                              use_repetition, extended)
                for move, p in zip(moves, move_probs):
                    # board=None: materialise lazy khi node được thăm
                    n.children[move] = Node(
                        None, child_prev, parent=n, prior=float(p), move=move,
                        no_progress=no_progress, check_rep=check_rep,
                    )

        # 3) Backup cả batch (mate: ưu tiên chiếu hết gần)
        for n in pending.values():
            v = values[id(n)]
            if (mate_dist and n._terminal
                    and n.terminal_value == -1.0):
                _backup(n, -MATE_SCORE_BASE, mate=True)
            else:
                _backup(n, v)

    # Policy target = phân phối số lượt thăm ở root
    root_moves = list(root.children.keys())
    # điểm mate dùng thang ±MATE_SCORE_BASE nội bộ -> kẹp để value báo ra
    # (UI/self-play) vẫn trong [-1, 1]
    root_value = max(-1.0, min(1.0, root.Q))
    if root_moves:
        counts = np.array([root.children[m].N for m in root_moves], dtype=np.float64)
        total = counts.sum()
        policy_target = np.zeros(POLICY_SIZE, dtype=np.float32)
        for move, c in zip(root_moves, counts):
            policy_target[move_to_index(move, root.board)] = c / total

        if temperature > 0:
            scaled = counts ** (1.0 / temperature)
            move_probs = scaled / scaled.sum()
        else:
            move_probs = (counts == counts.max()).astype(np.float64)
            move_probs /= move_probs.sum()
    else:
        # Trường hợp hiếm: root là terminal ngay từ đầu
        policy_target = np.zeros(POLICY_SIZE, dtype=np.float32)
        move_probs = np.array([], dtype=np.float64)

    return MCTSResult(policy_target, root_value, root_moves, move_probs,
                      root=root)
