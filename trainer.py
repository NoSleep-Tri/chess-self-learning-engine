"""Replay buffer, bước huấn luyện và checkpoint."""

from __future__ import annotations

import os
import random
from collections import deque
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


Example = Tuple[np.ndarray, np.ndarray, float]  # (planes, policy_target, value)


class ReplayBuffer:
    def __init__(self, max_size: int):
        self.data = deque(maxlen=max_size)

    def __len__(self) -> int:
        return len(self.data)

    def extend(self, examples: List[Example]) -> None:
        self.data.extend(examples)

    def sample(self, batch_size: int) -> List[Example]:
        return random.sample(self.data, min(batch_size, len(self.data)))


def current_lr(config, iteration: int) -> float:
    return config.lr * (config.lr_decay_rate ** (iteration // config.lr_decay_steps))


def train_epochs(model, optimizer, buffer: ReplayBuffer, config, iteration: int):
    """Train `epochs_per_iteration` epoch trên buffer. Trả về dict loss hoặc None."""
    if len(buffer) == 0:
        return None

    lr = current_lr(config, iteration)
    for group in optimizer.param_groups:
        group["lr"] = lr

    device = next(model.parameters()).device
    model.train()
    total_policy = total_value = total = 0.0
    steps = 0

    for _ in range(config.epochs_per_iteration):
        indices = list(range(len(buffer)))
        random.shuffle(indices)
        for start in range(0, len(indices), config.batch_size):
            batch = [buffer.data[i] for i in indices[start:start + config.batch_size]]
            if len(batch) < 2:
                continue

            planes = torch.from_numpy(np.stack([e[0] for e in batch])).to(device)
            target_p = torch.from_numpy(np.stack([e[1] for e in batch])).to(device)
            # Làm mềm nhãn value (±1 -> ±value_label_scale) ngay lúc tính loss:
            # áp đồng nhất cho buffer cũ lẫn mới, chặn tanh bão hoà -> giảm
            # độ tự tin giả ("lúc nào cũng chấm mình thắng"). Hoà (0) giữ nguyên.
            scale = float(getattr(config, "value_label_scale", 1.0))
            target_v = torch.tensor([e[2] * scale for e in batch],
                                    dtype=torch.float32, device=device)

            logits, value = model(planes)
            loss_policy = -(target_p * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            loss_value = ((value - target_v) ** 2).mean()
            loss = loss_policy + loss_value

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_policy += loss_policy.item()
            total_value += loss_value.item()
            total += loss.item()
            steps += 1

    if steps == 0:
        return None
    return {
        "lr": lr,
        "policy_loss": total_policy / steps,
        "value_loss": total_value / steps,
        "total_loss": total / steps,
        "steps": steps,
    }


def save_checkpoint(path: str, model, optimizer, buffer: ReplayBuffer,
                    config, iteration: int, extra: dict | None = None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "iteration": iteration,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config.__dict__,
        "buffer": list(buffer.data) if config.save_buffer else [],
        "extra": extra or {},
    }
    tmp = path + ".tmp"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)  # ghi nguyên tử: tránh file hỏng nếu crash giữa chừng
    except BaseException:
        try:
            os.remove(tmp)  # dọn file tạm dở dang (vd đầy đĩa) rồi ném lại
        except OSError:
            pass
        raise


def load_checkpoint(path: str, device: str = "cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=False)
