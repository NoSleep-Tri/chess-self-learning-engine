"""Replay buffer, bước huấn luyện và checkpoint."""

from __future__ import annotations

import os
import random
from collections import deque
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from chess_game import POLICY_SIZE, legal_indices_from_planes


Example = Tuple[np.ndarray, np.ndarray, float]  # (planes, policy_target, value)


def example_legal_indices(e, extended: bool = True,
                          history: int = 1) -> np.ndarray | None:
    """Chỉ số mọi nước hợp lệ của 1 ví dụ buffer (hoặc None nếu không có).

    Định dạng mới: (..., [3] = mảng legal) — data người, self-play, thầy.
    Ví dụ cũ (self-play 3-tuple, thầy 4-tuple nhãn reply) chưa lưu mảng
    legal -> giải mã bàn từ planes (chính xác, chậm hơn ~0.5ms/vị trí).
    """
    if len(e) > 3 and np.ndim(e[3]) > 0:
        return np.asarray(e[3], dtype=np.int64)
    return legal_indices_from_planes(e[0], extended, history)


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


def _stack_planes(samples, device) -> torch.Tensor:
    """Gộp N mảng planes (C,8,8) -> tensor (N,C,8,8) float32 trên device.

    Tạo MỘT LẦN cho cả epoch(s) thay vì np.stack từng batch: cắt tensor
    theo chỉ số gần như miễn phí trên CPU, bỏ được ~10-20ms Python/bước.
    """
    p0 = np.asarray(samples[0][0], dtype=np.float32)
    # channels_last: oneDNN conv2d nhanh hon NCHW (~+25%) — dat format tu
    # luc tao tensor thay vi moi batch phai .to() lai.
    out = torch.empty((len(samples),) + p0.shape, dtype=torch.float32,
                      device=device, memory_format=torch.channels_last)
    for i, e in enumerate(samples):
        out[i] = torch.from_numpy(np.asarray(e[0], dtype=np.float32))
    return out


def _dense_policies(samples, device) -> torch.Tensor:
    """Gộp nhãn policy (one-hot) -> (N, 4672) float32 trên device."""
    out = torch.zeros((len(samples), POLICY_SIZE), dtype=torch.float32,
                      device=device)
    for i, e in enumerate(samples):
        pol = e[1]
        if np.ndim(pol) == 0:
            idx = int(pol)
            if idx >= 0:
                out[i, idx] = 1.0
        elif np.any(pol):
            out[i] = torch.from_numpy(
                np.asarray(pol, dtype=np.float32).reshape(-1))
    return out


def _dense_values(samples, scale: float, device) -> torch.Tensor:
    """Gộp nhãn value đã làm mềm -> (N,) float32 trên device."""
    return torch.tensor([float(e[2]) * scale for e in samples],
                        dtype=torch.float32, device=device)


def _dense_replies(samples, device) -> torch.Tensor:
    """Nhãn nước TRA LOI (chi so nuoc doi thu di tiep) -> (N,) long.

    -1 = khong co nhan (mask): chi vi du teacher PV co o [3] (so nguyen);
    data self-play (3 tuple) / data nguoi (4 tuple nhung [3] = legal array,
    ndim > 0) deu bi loai bo.
    """
    out = torch.full((len(samples),), -1, dtype=torch.long, device=device)
    for i, e in enumerate(samples):
        # Mới: reply ở [4] (vì [3] = mảng legal). Cũ: reply ở [3] (số nguyên).
        if len(e) > 4 and np.ndim(e[4]) == 0:
            out[i] = int(e[4])
        elif len(e) == 4 and np.ndim(e[3]) == 0:
            out[i] = int(e[3])
    return out


def train_epochs(model, optimizer, buffer: ReplayBuffer, config, iteration: int):
    """Train `epochs_per_iteration` epoch trên buffer. Trả về dict loss hoặc None."""
    if len(buffer) == 0:
        return None

    lr = current_lr(config, iteration)
    for group in optimizer.param_groups:
        group["lr"] = lr

    device = next(model.parameters()).device
    model.train()
    total_policy = total_value = total_reply = total = 0.0
    steps = 0

    # Làm mềm nhãn value (±1 -> ±value_label_scale) ngay lúc tính loss:
    # áp đồng nhất cho buffer cũ lẫn mới, chặn tanh bão hoà -> giảm
    # độ tự tin giả ("lúc nào cũng chấm mình thắng"). Hoà (0) giữ nguyên.
    scale = float(getattr(config, "value_label_scale", 1.0))
    data = list(buffer.data)
    planes_all = _stack_planes(data, device)
    target_p_all = _dense_policies(data, device)
    target_v_all = _dense_values(data, scale, device)
    target_r_all = _dense_replies(data, device)
    ext = bool(getattr(config, "extended_state", False))
    hist = int(getattr(config, "history", 1))
    legal_all = [example_legal_indices(e, ext, hist) for e in data]
    masked_any = any(li is not None and li.size > 0 for li in legal_all)

    think_steps = max(1, int(getattr(config, "think_steps", 1)))
    think_prob = float(getattr(config, "think_prob", 0.0))
    reply_w = float(getattr(config, "reply_loss_weight", 0.0))
    value_w = float(getattr(config, "value_loss_weight", 1.0))

    for _ in range(config.epochs_per_iteration):
        indices = list(range(len(data)))
        random.shuffle(indices)
        idx_t = torch.tensor(indices, dtype=torch.long, device=device)
        n = len(indices)
        for start in range(0, n, config.batch_size):
            sel = idx_t[start:start + config.batch_size]
            if sel.numel() < 2:
                continue

            planes = planes_all[sel]
            target_p = target_p_all[sel]
            target_v = target_v_all[sel]
            target_r = target_r_all[sel]

            # "Nghi lap" (K-pass): ty le think_prob chay think_steps lan,
            # con lai think=1 -> K van duoc huyen luyen (chi it hon)
            think = think_steps if (think_steps > 1 and think_prob > 0
                                    and random.random() < think_prob) else 1

            logits, value, reply = model.forward_full(planes, think=think)
            if masked_any:
                # CE CHỈ trên nước hợp lệ (đúng thước đo eval/MCTS). Mask
                # thêm support của target để không bao giờ -inf nếu dữ liệu
                # lệch (an toàn). Ví dụ không có legal -> giữ nguyên 4672.
                sel_list = sel.tolist()
                mask_np = np.zeros((len(sel_list), POLICY_SIZE), dtype=np.bool_)
                for r, i in enumerate(sel_list):
                    li = legal_all[i]
                    if li is None or li.size == 0:
                        mask_np[r] = True
                    else:
                        mask_np[r, li] = True
                legal_mask = torch.from_numpy(mask_np).to(device)
                legal_mask |= (target_p > 0)
                logits = logits.masked_fill(~legal_mask, -1e9)
            loss_policy = -(target_p * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            loss_value = ((value - target_v) ** 2).mean()
            # Reply: mat nuoc doi thu TRA LOI — chi vi tri co label (teacher PV)
            mask = target_r >= 0
            if mask.any():
                loss_reply = F.cross_entropy(reply[mask], target_r[mask])
            else:
                loss_reply = torch.zeros((), device=device)
            loss = (loss_policy + value_w * loss_value
                    + reply_w * loss_reply)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_policy += loss_policy.item()
            total_value += loss_value.item()
            total_reply += loss_reply.item()
            total += loss.item()
            steps += 1

    if steps == 0:
        return None
    return {
        "lr": lr,
        "policy_loss": total_policy / steps,
        "value_loss": total_value / steps,
        "reply_loss": total_reply / steps,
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
