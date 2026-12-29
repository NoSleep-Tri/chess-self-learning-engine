"""Gói "bộ não" AI (checkpoint) thành MỘT file HTML tự chứa để mở lên đấu ngay.

Cách chạy:
    python export_html.py
    python export_html.py --checkpoint checkpoints/latest.pt --output brain.html

Kỹ thuật gói:
  - Gộp BatchNorm vào lớp Conv đứng trước (folding) cho nhẹ và nhanh.
  - Lượng tử hoá trọng số Conv/Linear thành int16 theo từng tensor (giữ
    nguyên độ chính xác thực tế), bias giữ float32.
  - Toàn bộ (trọng số + bộ luật cờ + MCTS + giao diện) nằm trong brain.html,
    không cần PyTorch/mạng khi mở trong trình duyệt.

Yêu cầu checkpoint: history == 1 và không dùng repetition plane (đúng với
cấu hình hiện tại), nếu không script sẽ báo rõ thay vì xuất file sai lệch.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from chess_game import planes_count
from config import Config
from network import ChessNet
from trainer import load_checkpoint

SCRIPT_DIR = Path(__file__).resolve().parent
BN_EPS_FALLBACK = 1e-5


def fold_conv_bn(conv: torch.nn.Module, bn: torch.nn.Module):
    """(Conv không bias + BatchNorm) -> (W, b) tương đương, xuất phát từ module thật."""
    W = conv.weight.detach().float()
    out = W.shape[0]
    if conv.bias is not None:
        b0 = conv.bias.detach().float()
    else:
        b0 = torch.zeros(out)
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.float()
    var = bn.running_var.float()
    eps = float(getattr(bn, "eps", BN_EPS_FALLBACK))
    scale = gamma / torch.sqrt(var + eps)
    W2 = W * scale.reshape(-1, 1, 1, 1)
    b2 = beta + (b0 - mean) * scale
    return W2, b2


def quantize_int16(t: torch.Tensor) -> dict:
    """Lượng tử int16 theo từng kênh đầu ra (hàng đầu tiên của tensor).

    Per-tensor absmax làm sai lệch value ~0.0016 (vượt ngưỡng parity 0.001);
    per-channel (mỗi output channel/feature 1 scale) giảm còn ~0.0003–0.0005.
    """
    t = t.detach().float()
    rows = t.reshape(t.shape[0], -1) if t.dim() >= 2 else t.reshape(1, -1)
    mx = rows.abs().amax(dim=1)
    scale = torch.where(mx > 0, mx / 32767.0, torch.ones_like(mx))
    q = torch.clamp(torch.round(rows / scale[:, None]), -32767, 32767).to(torch.int16)
    return {"scales": base64.b64encode(
                scale.numpy().astype("<f4").tobytes()).decode(),
            "b64": base64.b64encode(
                q.reshape(-1).numpy().astype("<i2").tobytes()).decode()}


def pack_bias(b: torch.Tensor) -> str:
    return base64.b64encode(b.detach().float().numpy().astype("<f4").tobytes()).decode()


def pack_conv(conv, bn) -> dict:
    W, b = fold_conv_bn(conv, bn)
    return {"w": quantize_int16(W), "b": pack_bias(b)}


def pack_linear(lin: torch.nn.Module) -> dict:
    return {"w": quantize_int16(lin.weight), "b": pack_bias(lin.bias)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Gói checkpoint thành brain.html")
    ap.add_argument("--checkpoint", default=None,
                    help="mặc định: sf_distill_best.pt, best.pt, latest.pt")
    ap.add_argument("--template", default=str(SCRIPT_DIR / "brain_template.html"))
    ap.add_argument("--output", default=str(SCRIPT_DIR / "brain.html"))
    args = ap.parse_args()

    ckpt_path = args.checkpoint
    if ckpt_path is None:
        for cand in ("checkpoints/sf_distill_best.pt", "checkpoints/best.pt", "checkpoints/latest.pt"):
            if (SCRIPT_DIR / cand).exists():
                ckpt_path = str(SCRIPT_DIR / cand)
                break
    if ckpt_path is None or not Path(ckpt_path).exists():
        raise SystemExit("Không tìm thấy checkpoint (checkpoints/best.pt hoặc latest.pt).")

    ckpt = load_checkpoint(ckpt_path, "cpu")
    cfg = Config(**ckpt["config"])
    if cfg.history != 1:
        raise SystemExit(f"Chỉ hỗ trợ history==1 (checkpoint đang là {cfg.history}).")
    if cfg.use_repetition_plane:
        raise SystemExit("Checkpoint dùng repetition plane — brain.html chưa hỗ trợ, "
                         "hãy train lại với use_repetition_plane=False.")

    model = ChessNet(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    payload = {
        "meta": {
            "channels": cfg.num_channels,
            "blocks": cfg.num_blocks,
            "history": cfg.history,
            "extended": bool(cfg.extended_state),
            "planes": planes_count(bool(cfg.extended_state)),
            "iteration": int(ckpt["iteration"]),
            "params": int(sum(p.numel() for p in model.parameters())),
        },
        "input": pack_conv(model.input_conv[0], model.input_conv[1]),
        "blocks": [
            {"c1": pack_conv(b.conv1, b.bn1), "c2": pack_conv(b.conv2, b.bn2)}
            for b in model.blocks
        ],
        "polConv": pack_conv(model.policy_head[0], model.policy_head[1]),
        "polLin": pack_linear(model.policy_head[4]),
        "valConv": pack_conv(model.value_head[0], model.value_head[1]),
        "valLin1": pack_linear(model.value_head[4]),
        "valLin2": pack_linear(model.value_head[6]),
    }

    template = Path(args.template).read_text(encoding="utf-8")
    if template.count("__MODEL_JSON__") != 1:
        raise SystemExit("Template phải chứa đúng 1 placeholder __MODEL_JSON__.")
    html = template.replace("__MODEL_JSON__",
                            json.dumps(payload, separators=(",", ":")))
    out = Path(args.output)
    out.write_text(html, encoding="utf-8")

    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Đã xuất {out} ({size_mb:.2f} MB)")
    print(f"Checkpoint: {ckpt_path} | iteration {payload['meta']['iteration']} | "
          f"{payload['meta']['channels']} kênh x {payload['meta']['blocks']} block | "
          f"{payload['meta']['planes']} planes | {payload['meta']['params']:,} tham số")
    print("Mở file bằng trình duyệt để đấu với AI (không cần PyTorch/mạng).")


if __name__ == "__main__":
    main()
