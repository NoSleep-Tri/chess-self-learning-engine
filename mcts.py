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
    __slots__ = ("board", "prev_planes", "parent", "prior", "move",
                 "children", "W", "N", "_terminal", "terminal_value",
                 "no_progress")

    def __init__(self, board: chess.Board, prev_planes: List[np.ndarray],
                 parent: Optional["Node"] = None, prior: float = 0.0,
                 move: Optional[chess.Move] = None, no_progress: int = 100):
        self.board = board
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


def _select_child(node: Node, cpuct: float) -> Node:
    sqrt_n = math.sqrt(node.N)
    best, best_score = None, -1e18
    for child in node.children.values():
        q = -child.Q if child.N > 0 else 0.0
        u = cpuct * child.prior * sqrt_n / (1.0 + child.N)
        score = q + u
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


def run_mcts(root_board: chess.Board, root_prev_planes: List[np.ndarray],
             network, config, temperature: float = 1.0,
             add_noise: bool = False) -> MCTSResult:
    history = config.history
    cpuct = float(config.cpuct)
    no_progress = getattr(config, "no_progress_plies", 60)
    root = Node(root_board, root_prev_planes, no_progress=no_progress)
    use_repetition = getattr(config, "use_repetition_plane", False)
    extended = getattr(config, "extended_state", False)

    for _ in range(config.num_simulations):
        node = root

        # 1) Selection: đi xuống đến node chưa mở rộng
        #    (node có children chắc chắn không terminal -> khỏi gọi outcome())
        while node.children:
            node = _select_child(node, cpuct)

        # 2) Evaluation + expansion
        if node.terminal:
            value = node.terminal_value
        else:
            planes = board_to_input(node.board, node.prev_planes, history,
                                    use_repetition, extended)
            logits, value = network.predict(planes)
            moves, mask = legal_policy_mask(node.board)
            indices = [move_to_index(m, node.board) for m in moves]
            move_probs = masked_softmax(logits, mask)[indices].copy()

            # Dirichlet noise chỉ thêm ở root để tăng khám phá
            if node is root and add_noise and moves:
                noise = np.random.dirichlet(
                    np.full(len(moves), config.dirichlet_alpha)
                )
                move_probs = ((1 - config.dirichlet_epsilon) * move_probs
                              + config.dirichlet_epsilon * noise)

            child_prev = next_prev_planes(node.prev_planes, node.board, history,
                                          use_repetition, extended)
            for move, p in zip(moves, move_probs):
                child_board = node.board.copy()
                child_board.push(move)
                node.children[move] = Node(
                    child_board, child_prev, parent=node, prior=float(p), move=move,
                    no_progress=no_progress,
                )

        # 3) Backup
        _backup(node, value)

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

    return MCTSResult(policy_target, root_value, root_moves, move_probs)
