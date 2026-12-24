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

from chess_game import (
    POLICY_SIZE,
    board_to_input,
    cheap_terminal_value,
    legal_policy_mask,
    masked_softmax,
    move_to_index,
    next_prev_planes,
)


class Node:
    __slots__ = ("_board", "prev_planes", "parent", "prior", "move",
                 "children", "W", "N", "_terminal", "terminal_value",
                 "no_progress")

    def __init__(self, board: Optional[chess.Board],
                 prev_planes: List[np.ndarray],
                 parent: Optional["Node"] = None, prior: float = 0.0,
                 move: Optional[chess.Move] = None, no_progress: int = 100):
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
    def terminal(self) -> bool:
        if self._terminal is None:
            value = cheap_terminal_value(self.board, self.no_progress)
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


def _backup(node: Optional[Node], value: float) -> None:
    """value là giá trị từ góc nhìn của `node`; đảo dấu khi đi lên."""
    while node is not None:
        node.W += value
        node.N += 1
        value = -value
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


def run_mcts(root_board: chess.Board, root_prev_planes: List[np.ndarray],
             network, config, temperature: float = 1.0,
             add_noise: bool = False,
             reuse_root: Optional[Node] = None) -> MCTSResult:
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
        root = Node(root_board, root_prev_planes, no_progress=no_progress)
    if add_noise and root.children:
        # root đã được mở rộng từ lượt trước -> blend noise vào prior cũ
        _blend_root_noise(root, config)

    batch_size = max(1, int(getattr(config, "mcts_batch", 1)))
    sims_done = 0
    while sims_done < config.num_simulations:
        # 1) Selection: đi xuống đến node chưa mở rộng, gom K node lá.
        #    Node đã chọn nhưng CHƯA mở rộng bị gắn "virtual loss" tạm thời
        #    (W += 1, N += 1 -> Q cao bất thường -> lượt chọn sau né sang
        #    nhánh khác). Nhờ vậy lô đầy K node THẬT sự thay vì flush từng
        #    cái một (node chờ N=0 bị chọn lại hoài -> mất hết lợi thế batch).
        #    Virtual loss được gỡ sạch trước khi backup -> số liệu cuối cùng
        #    y như tuần tự.
        pending: Dict[int, Node] = {}
        virt: Dict[int, int] = {}        # id(node) -> số lần gắn virtual loss
        attempts = 0
        max_attempts = batch_size * 64   # chống vòng lặp vô hạn (hiếm)
        while sims_done < config.num_simulations and attempts < max_attempts:
            attempts += 1
            node = root
            while node.children:      # node có children -> không terminal
                node = _select_child(node, cpuct)
            key = id(node)
            if key in pending:
                if node is root:
                    break  # root đang chờ (ván mới) -> flush ngay, mở rộng
                node.W += 1.0          # virtual loss (xem trên)
                node.N += 1
                virt[key] = virt.get(key, 0) + 1
                continue               # chọn lại (sims chưa tính)
            pending[key] = node
            sims_done += 1
            if len(pending) >= batch_size:
                break

        # Gỡ virtual loss TRƯỚC khi đọc/ghi bất kỳ thống kê nào
        for key, cnt in virt.items():
            n = pending[key]
            n.W -= float(cnt)
            n.N -= cnt

        # 2) Evaluation + expansion: 1 lượt forward cho cả lô node cần NN
        need = [n for n in pending.values() if not n.terminal]
        values: Dict[int, float] = {
            id(n): n.terminal_value for n in pending.values() if n.terminal
        }
        if need:
            # prealloc thay np.stack: stack ~1.2ms/lần (874 lần/ván = 1s)
            p0 = board_to_input(need[0].board, need[0].prev_planes, history,
                                use_repetition, extended)
            planes = np.empty((len(need),) + p0.shape, dtype=np.float32)
            planes[0] = p0
            for i in range(1, len(need)):
                ni = need[i]
                planes[i] = board_to_input(ni.board, ni.prev_planes, history,
                                           use_repetition, extended)
            logits_b, vals_b = network.predict_batch(planes)
            for i, n in enumerate(need):
                values[id(n)] = float(vals_b[i])
                logits = logits_b[i]
                moves, mask, indices = legal_policy_mask(n.board)
                move_probs = masked_softmax(logits, mask)[indices].copy()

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
                        no_progress=no_progress,
                    )

        # 3) Backup cả batch
        for n in pending.values():
            _backup(n, values[id(n)])

    # Policy target = phân phối số lượt thăm ở root
    root_moves = list(root.children.keys())
    root_value = root.Q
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
