"""Mạng neural policy + value (kiến trúc residual CNN của AlphaZero)."""

from __future__ import annotations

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

    def forward(self, x: torch.Tensor):
        x = self.input_conv(x)
        x = self.blocks(x)
        policy = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return policy, value

    @torch.no_grad()
    def predict(self, planes: np.ndarray) -> tuple[np.ndarray, float]:
        """Inference 1 vị trí. Trả về (logits 4672, value)."""
        self.eval()
        t = torch.from_numpy(planes).unsqueeze(0).to(next(self.parameters()).device)
        policy, value = self(t)
        return policy.cpu().numpy()[0], float(value.item())
