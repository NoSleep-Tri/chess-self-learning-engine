"""Điểm khởi động: tự chơi -> huấn luyện -> checkpoint -> lặp lại mãi.

Ví dụ:
    python train.py                        # chạy vô hạn, cấu hình mặc định
    python train.py --num-simulations 40 --games-per-iteration 8
    python train.py --resume-from checkpoints/latest.pt
    python train.py --smoke-test           # kiểm tra pipeline trong 1 ván
"""

from __future__ import annotations

import os
import random
import shutil
import sys
from collections import deque
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch

# Console Windows mặc định cp1252 không in được tiếng Việt
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from config import Config
from evaluate import play_match
from network import ChessNet
from self_play import play_game
from teacher import run_teacher_phase
from trainer import (ReplayBuffer, load_checkpoint, save_checkpoint,
                     train_epochs)


def log(message: str, log_file: str) -> None:
    line = message
    print(line, flush=True)
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _free_mb(path: str) -> int:
    """Dung lượng trống (MB) của ổ chứa `path`, đi lên thư mục cha nếu chưa có."""
    p = os.path.abspath(path or ".")
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free // (1024 * 1024)


def safe_save(path: str, model, optimizer, buffer, config, iteration: int,
              extra: dict, essential: bool = False) -> bool:
    """Lưu checkpoint nhưng không làm sập tiến trình khi đĩa đầy/lỗi ghi.

    File không thiết yếu (best/snapshot) bị bỏ qua khi đĩa còn ít hơn
    `config.min_free_mb`. Lỗi ghi được log lại và thử tiếp iteration sau.
    """
    directory = os.path.dirname(path)
    name = os.path.basename(path)
    if not essential and _free_mb(directory) < config.min_free_mb:
        log(f"  [save] Bo qua {name}: dia con {_free_mb(directory)}MB "
            f"< nguong {config.min_free_mb}MB", config.log_file)
        return False
    try:
        save_checkpoint(path, model, optimizer, buffer, config, iteration, extra)
        return True
    except (OSError, RuntimeError) as exc:
        log(f"  [save] Loi ghi {name}: {exc} (tien trinh tiep tuc, thu lai sau)",
            config.log_file)
        return False


def prune_snapshots(checkpoint_dir: str, keep: int) -> None:
    """Xoá các file iter_*.pt cũ nhất, chỉ giữ lại `keep` file gần nhất."""
    if keep <= 0:
        return
    names = sorted(n for n in os.listdir(checkpoint_dir)
                   if n.startswith("iter_") and n.endswith(".pt"))
    for name in names[:max(0, len(names) - keep)]:
        try:
            os.remove(os.path.join(checkpoint_dir, name))
        except OSError:
            pass


def build(config: Config):
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    torch.set_num_threads(config.num_threads)

    device = torch.device(config.device)
    model = ChessNet(config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    buffer = ReplayBuffer(config.replay_buffer_size)
    return model, optimizer, buffer, device


def main() -> None:
    config = Config.from_args()
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # Khi resume: kiến trúc mạng phải lấy từ checkpoint, không phải CLI
    resume_ckpt = None
    if config.resume_from:
        resume_ckpt = load_checkpoint(config.resume_from, config.device)
        saved = Config(**resume_ckpt["config"])
        config.num_channels = saved.num_channels
        config.num_blocks = saved.num_blocks
        config.history = saved.history
        config.extended_state = getattr(saved, "extended_state", False)
    config.to_json(os.path.join(config.checkpoint_dir, "config.json"))

    model, optimizer, buffer, device = build(config)
    start_iteration = 0
    best_state = deepcopy(model.state_dict())

    if resume_ckpt is not None:
        ckpt = resume_ckpt
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if config.fresh_buffer:
            buffer.data = deque(maxlen=config.replay_buffer_size)
            log(f"Bỏ qua replay buffer cũ ({len(ckpt['buffer'])} examples), "
                "bắt đầu buffer mới từ model hiện tại", config.log_file)
        else:
            buffer.data = deque(ckpt["buffer"], maxlen=config.replay_buffer_size)
        start_iteration = ckpt["iteration"] + 1
        if ckpt["extra"].get("best_state") is not None:
            best_state = ckpt["extra"]["best_state"]
        log(f"Đã tiếp tục từ {config.resume_from} (iteration {start_iteration})",
            config.log_file)

    if config.smoke_test:
        log("=== SMOKE TEST ===", config.log_file)
        examples, info = play_game(model, config)
        buffer.extend(examples)
        stats = train_epochs(model, optimizer, buffer, config, 0)
        log(f"Ván thử: {info} | examples={len(examples)} | train={stats}",
            config.log_file)
        log("Pipeline OK. Dùng 'python train.py' để bắt đầu huấn luyện.",
            config.log_file)
        return

    iteration = start_iteration
    try:
        while True:
            if config.max_iterations > 0 and iteration >= config.max_iterations:
                log(f"Đã đạt max_iterations={config.max_iterations}. Dừng.",
                    config.log_file)
                break

            log(f"\n===== ITERATION {iteration} =====", config.log_file)
            teacher_on = (getattr(config, "teacher_every", 0) > 0
                          and bool(getattr(config, "teacher_stockfish", "")))
            all_positions = []
            for g in range(config.games_per_iteration):
                if teacher_on:
                    examples, info, positions = play_game(
                        model, config, collect_positions=True)
                    all_positions.extend(positions)
                else:
                    examples, info = play_game(model, config)
                buffer.extend(examples)
                log(f"  ván {g + 1}/{config.games_per_iteration}: {info} "
                    f"| examples={len(examples)} | buffer={len(buffer)}",
                    config.log_file)

            # Thầy Stockfish chấm các vị trí vừa tự chơi (imitation learning)
            if (teacher_on and iteration % config.teacher_every == 0
                    and all_positions):
                tstats = run_teacher_phase(all_positions, buffer, config)
                if tstats:
                    log(f"  teacher: {tstats}", config.log_file)

            stats = train_epochs(model, optimizer, buffer, config, iteration)
            log(f"  train: {stats}", config.log_file)

            accepted = True
            if config.use_gating and iteration > 0:
                best_model = ChessNet(config).to(device)
                best_model.load_state_dict(best_state)
                score = play_match(model, best_model, config)
                log(f"  gating: model mới vs best = {score:.3f}", config.log_file)
                if score >= 0.55:
                    best_state = deepcopy(model.state_dict())
                else:
                    model.load_state_dict(best_state)
                    accepted = False
                    log("  gating: giữ lại model cũ", config.log_file)

            latest = os.path.join(config.checkpoint_dir, "latest.pt")
            extra = {"best_state": best_state, "accepted": accepted}
            # Buffer chỉ nằm trong latest.pt (để resume chính xác). best.pt và
            # snapshot bỏ buffer cho nhẹ: chứa 20.000 examples -> ~477MB/file,
            # ghi 3 file/iteration là nguyên nhân đầy đĩa.
            snapshot_config = replace(config, save_buffer=False)
            safe_save(latest, model, optimizer, buffer, config,
                      iteration, extra, essential=True)

            if not config.use_gating or accepted:
                safe_save(os.path.join(config.checkpoint_dir, "best.pt"),
                          model, optimizer, buffer, snapshot_config,
                          iteration, extra)

            if iteration % config.save_every == 0:
                snap_path = os.path.join(
                    config.checkpoint_dir, f"iter_{iteration:05d}.pt")
                if safe_save(snap_path, model, optimizer, buffer,
                             snapshot_config, iteration, extra):
                    prune_snapshots(config.checkpoint_dir, config.max_snapshots)
            iteration += 1

    except KeyboardInterrupt:
        log("\nNhận Ctrl+C -> đang lưu checkpoint cuối cùng...", config.log_file)
        safe_save(os.path.join(config.checkpoint_dir, "latest.pt"),
                  model, optimizer, buffer, config, iteration,
                  {"best_state": best_state, "accepted": True}, essential=True)
        log("Đã lưu xong. Hẹn gặp lại!", config.log_file)


if __name__ == "__main__":
    main()
