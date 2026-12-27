"""Mạng neural policy + value (kiến trúc residual CNN của AlphaZero)."""

from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_game import POLICY_SIZE, planes_count


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


def _fold_conv_bn(W, gamma, beta, mean, var, eps, bias=None):
    """Gộp BatchNorm (eval) vào Conv: W' = W * s, b' = beta + (b - mean) * s."""
    s = gamma / torch.sqrt(var + eps)
    W2 = W * s.reshape(-1, 1, 1, 1)
    b2 = beta - mean * s
    if bias is not None:
        b2 = b2 + bias
    return W2.contiguous(), b2.contiguous()


class FoldedNet(nn.Module):
    """Bản inference đã gộp BN vào Conv (chỉ math tương đương khi eval).

    Dùng cho predict_batch (MCTS/self-play): bỏ ~5 BatchNorm + Python module
    dispatch mỗi lượt forward; TorchScript trace (+ freeze) giảm overhead
    Python/aten ~25-35% so với eager + channels_last.
    """

    def __init__(self, model: "ChessNet"):
        super().__init__()
        sd = model.state_dict()

        def reg(name, t):
            self.register_buffer(name, t)

        # input conv
        W, b = _fold_conv_bn(
            sd["input_conv.0.weight"], sd["input_conv.1.weight"],
            sd["input_conv.1.bias"], sd["input_conv.1.running_mean"],
            sd["input_conv.1.running_var"], float(model.input_conv[1].eps))
        reg("in_w", W); reg("in_b", b)
        n_blocks = len(model.blocks)
        self.n_blocks = n_blocks
        for i in range(n_blocks):
            blk = model.blocks[i]
            p = f"blocks.{i}."
            for j, (convs, bns) in enumerate(((blk.conv1, blk.bn1),
                                              (blk.conv2, blk.bn2)), 1):
                W, b = _fold_conv_bn(
                    sd[p + f"conv{j}.weight"], sd[p + f"bn{j}.weight"],
                    sd[p + f"bn{j}.bias"], sd[p + f"bn{j}.running_mean"],
                    sd[p + f"bn{j}.running_var"], float(bns.eps))
                reg(f"b{i}_c{j}_w", W); reg(f"b{i}_c{j}_b", b)
        W, b = _fold_conv_bn(
            sd["policy_head.0.weight"], sd["policy_head.1.weight"],
            sd["policy_head.1.bias"], sd["policy_head.1.running_mean"],
            sd["policy_head.1.running_var"], float(model.policy_head[1].eps))
        reg("pol_c_w", W); reg("pol_c_b", b)
        reg("pol_w", sd["policy_head.4.weight"].contiguous())
        reg("pol_b", sd["policy_head.4.bias"].contiguous())
        W, b = _fold_conv_bn(
            sd["value_head.0.weight"], sd["value_head.1.weight"],
            sd["value_head.1.bias"], sd["value_head.1.running_mean"],
            sd["value_head.1.running_var"], float(model.value_head[1].eps))
        reg("val_c_w", W); reg("val_c_b", b)
        reg("val_w1", sd["value_head.4.weight"].contiguous())
        reg("val_b1", sd["value_head.4.bias"].contiguous())
        reg("val_w2", sd["value_head.6.weight"].contiguous())
        reg("val_b2", sd["value_head.6.bias"].contiguous())

    def forward(self, x: torch.Tensor):
        x = x.to(memory_format=torch.channels_last)
        h = F.relu(F.conv2d(x, self.in_w, self.in_b, padding=1))
        for i in range(self.n_blocks):
            W1 = getattr(self, f"b{i}_c1_w"); b1 = getattr(self, f"b{i}_c1_b")
            W2 = getattr(self, f"b{i}_c2_w"); b2 = getattr(self, f"b{i}_c2_b")
            y = F.relu(F.conv2d(h, W1, b1, padding=1))
            y = F.conv2d(y, W2, b2, padding=1)
            h = F.relu(y + h)
        p = F.relu(F.conv2d(h, self.pol_c_w, self.pol_c_b))
        p = F.linear(p.flatten(1), self.pol_w, self.pol_b)
        v = F.relu(F.conv2d(h, self.val_c_w, self.val_c_b))
        v = F.relu(F.linear(v.flatten(1), self.val_w1, self.val_b1))
        v = torch.tanh(F.linear(v, self.val_w2, self.val_b2)).squeeze(-1)
        return p, v


class ChessNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        in_channels = planes_count(getattr(config, "extended_state", False)) * config.history
        c = config.num_channels

        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(c) for _ in range(config.num_blocks)])

        # Policy head: logits cho 4672 nước
        self.policy_head = nn.Sequential(
            nn.Conv2d(c, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 8 * 8, POLICY_SIZE),
        )
        # Value head: scalar in [-1, 1]
        self.value_head = nn.Sequential(
            nn.Conv2d(c, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 8, c),
            nn.ReLU(),
            nn.Linear(c, 1),
            nn.Tanh(),
        )
        # Dau "suy nghi": du doan nuoc TRA LOI tot nhat cua DOI THU
        # (label tu teacher PV — nuoc ke ngay sau nuoc minh di). Chi tinh
        # trong forward_full (train) -> predict/export khong tang chi phi.
        self.reply_head = nn.Sequential(
            nn.Conv2d(c, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 8 * 8, POLICY_SIZE),
        )

        # detach reply khoi trunk: gradient reply khong day duoc hinh
        # (mac dinh True — lan dau noi reply vao trunk day top-1 42->31%)
        self._reply_detach = bool(getattr(config, "reply_detach", True))
        self._fwd = None  # torch.compile(_forward_body) neu enable_compile()
        self._fast_body = None        # FoldedNet (lazy, eval-only)
        self._fast_failed = False
        self._fast_enabled = bool(getattr(config, "fast_inference", True))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Tự động xóa cache fast để lần predict_batch sau dựng lại từ weights mới.
        self._fast_body = None
        self._fast_failed = False
        # Tuong thich noi bo: checkpoint cu (truoc reply_head) van load duoc —
        # cac tensor thieu la dau moi -> giu nguyen khoi tao ban dau.
        if strict:
            missing = set(self.state_dict()) - set(state_dict)
            if missing and all(k.startswith("reply_head") for k in missing):
                print(f"  [net] checkpoint cu -> khoi tao reply_head moi "
                      f"({len(missing)} tensor)", flush=True)
                strict = False
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def train(self, mode: bool = True):
        # Khi vào train mode, weights sẽ đổi -> bỏ bản folded/JIT cũ.
        if mode:
            self._fast_body = None
        return super().train(mode)

    def _ensure_fast(self) -> bool:
        """Dựng FoldedNet + TorchScript trace (math tương đương eval)."""
        if not self._fast_enabled or self._fast_failed:
            return False
        if self._fast_body is not None:
            return True
        try:
            body = FoldedNet(self).eval()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    in_c = self.input_conv[0].in_channels
                    traced = torch.jit.trace(body, torch.zeros(2, in_c, 8, 8))
                    traced = torch.jit.freeze(traced)
                traced.eval()
                body = traced
            except Exception:
                pass  # giữ FoldedNet eager nếu JIT không hỗ trợ
            self._fast_body = body
            return True
        except Exception as ex:
            self._fast_failed = True
            print(f"  [fast] khong dung duoc -> eager: "
                  f"{ex.__class__.__name__}: {str(ex)[:160]}", flush=True)
            return False

    def enable_compile(self) -> bool:
        """JIT torch.compile (inductor CPU) cho forward.

        Toc do do duoc (i5-8250U, so voi eager): train step x1.57,
        inference x1.7 (fusion conv+bn+relu+residual, vo hieu hoa
        Python dispatch). Can cl.exe + INCLUDE (vcvars64) — neu thieu
        -> giu eager, khong rot.
        """
        if self._fwd is not None:
            return True
        snapshot = None
        try:
            was_training = self.training
            c = self.input_conv[0].in_channels
            # Anh sach truoc probe: forward train-mode bang zeros se lam
            # lon BN running stats -> snapshot tra lai ngay sau do.
            snapshot = {k: v.clone() for k, v in self.state_dict().items()}
            self._fwd = torch.compile(self._forward_body)
            # Probe 2 do thi: eval (self-play/eval) + train+backward (RL/anchor)
            self.eval()
            with torch.inference_mode():
                self._fwd(torch.zeros(64, c, 8, 8))
            self.train()
            p, v = self._fwd(torch.zeros(64, c, 8, 8))
            (p.sum() + v.sum()).backward()
            self.zero_grad(set_to_none=True)
            self.load_state_dict(snapshot)  # tra BN stats bi lam lon boi zeros
            self.train(was_training)        # tra dung trang thai ban dau
            return True
        except Exception as ex:
            self._fwd = None
            try:
                self.zero_grad(set_to_none=True)
                if snapshot is not None:
                    self.load_state_dict(snapshot)
                self.eval()
            except Exception:
                pass
            print(f"  [compile] khong dung duoc -> giu eager: "
                  f"{ex.__class__.__name__}: {str(ex)[:200]}", flush=True)
            return False

    def _forward_body(self, x: torch.Tensor, think: int = 1,
                      with_reply: bool = False):
        # channels_last: oneDNN xu ly nhanh hon NCHW (+25% eager,
        # x2 voi inductor). No-op neu input da dung format.
        x = x.to(memory_format=torch.channels_last)
        h = self.input_conv(x)
        # "Nghi lặp": blocks (trong so CHUNG) ap think lan. think=1 -> y het
        # ban cu (bit-identical, brain.html parity giu nguyen); think=2 -> moi
        # lan lap la mot buoc refine, hoc chung weights (Universal-Transformer).
        k = max(1, int(think))
        h = self.blocks(h)          # pass 1: BN binh thuong (batch stats)
        if k > 1:
            # Pass 2+: BN EVAL — dung running stats, KHONG cap nhat.
            # Neu khong: running stats bi hon hop phan phoi pass-1/pass-2 ->
            # inference think=1 sai lech (think_prob=0.1 da gay rot top-1
            # 41.2 -> 36.8). BN-eval = dung chinh trang thai inference.
            was = self.blocks.training
            self.blocks.eval()
            try:
                for _ in range(k - 1):
                    h = self.blocks(h)
            finally:
                self.blocks.train(was)
        policy = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        if with_reply:
            # reply_doc: gradient chi cap cho reply_head, khong vao trunk
            rep_in = h.detach() if self._reply_detach else h
            return policy, value, self.reply_head(rep_in)
        return policy, value

    def forward(self, x: torch.Tensor, think: int = 1):
        # Dinh dang cu (policy, value) — toan bo call site cu khong doi.
        if self._fwd is None:
            return self._forward_body(x, think, False)
        return self._fwd(x, think, False)

    def forward_full(self, x: torch.Tensor, think: int = 1):
        """(policy, value, reply) — duong TRAIN; reply = nuoc doi thu tra loi."""
        if self._fwd is None:
            return self._forward_body(x, think, True)
        return self._fwd(x, think, True)

    @torch.no_grad()
    def predict(self, planes: np.ndarray) -> tuple[np.ndarray, float]:
        """Inference 1 vị trí. Trả về (logits 4672, value)."""
        if self.training:            # chỉ gọi eval() 1 lần, không mỗi predict
            self.eval()
        if self._ensure_fast():
            with torch.inference_mode():
                t = torch.from_numpy(np.ascontiguousarray(planes)).float().unsqueeze(0)
                policy, value = self._fast_body(t)
            return policy.cpu().numpy()[0], float(value.item())
        with torch.inference_mode():
            t = torch.from_numpy(planes).unsqueeze(0).to(
                next(self.parameters()).device)
            policy, value = self(t)
        return policy.cpu().numpy()[0], float(value.item())

    @torch.no_grad()
    def predict_batch(self, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Inference N vị trí trong 1 lượt forward (MCTS dùng khi mcts_batch>1).

        planes: (N, C, 8, 8) float32 -> (logits (N,4672), values (N,)).
        Batch lớn hơn = lợi thế CPU: mỗi lượt forward amortize overhead
        Python/torch, thay vì N lượt predict đơn lẻ ~5ms mỗi lượt.
        """
        if self.training:
            self.eval()
        if self._ensure_fast():
            with torch.inference_mode():
                t = torch.from_numpy(np.ascontiguousarray(planes)).float()
                logits, value = self._fast_body(t)
            return logits.cpu().numpy(), value.cpu().numpy()
        with torch.inference_mode():
            t = torch.from_numpy(planes).float().to(
                next(self.parameters()).device)
            policy, value = self(t)
        return policy.cpu().numpy(), value.cpu().numpy()
