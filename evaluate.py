"""Đấu so sánh hai model (dùng cho gating và kiểm tra tiến bộ)."""

from __future__ import annotations

from dataclasses import replace

import chess
import numpy as np

from mcts import run_mcts


def play_match(net1, net2, config, games: int | None = None) -> float:
    """Trả về tỉ lệ điểm của net1 (thắng=1, hoà=0.5, thua=0)."""
    games = games or config.eval_games
    cfg = replace(config, num_simulations=config.eval_simulations,
                  temp_initial=0.0, temp_moves=0)
    total = 0.0

    for g in range(games):
        board = chess.Board()
        net1_white = (g % 2 == 0)

        plies = 0
        while board.outcome(claim_draw=False) is None and plies < config.max_plies:
            network = net1 if (board.turn == chess.WHITE) == net1_white else net2
            result = run_mcts(board, [], network, cfg,
                              temperature=0.0, add_noise=False)
            if not result.moves:
                break
            move = result.moves[int(np.argmax(result.move_probs))]
            board.push(move)
            plies += 1

        outcome = board.outcome(claim_draw=False)
        if outcome is not None and outcome.winner is not None:
            net1_won = (outcome.winner == chess.WHITE) == net1_white
            total += 1.0 if net1_won else 0.0
        else:
            total += 0.5

    return total / games
