"""Export checkpoint -> ONNX (folded Conv+BN, float32) cho app Android.

Cach dung:
    python export_onnx.py
    python export_onnx.py --checkpoint checkpoints/sf_distill_best.pt --config-from checkpoints/boost_full.pt --output android/app/src/main/assets/model.onnx

Input:  "input"  float32 [B, planes, 8, 8] (planes=20 voi extended_state)
Output: "logits" float32 [B, 4672]
        "value"  float32 [B]

Mac dinh export 2 model batch tinh (static) de XNNPACK/Gemm khong gap
loi dynamic batch: model.onnx (B=1) va model_b8.onnx (B=8).
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

from chess_game import planes_count
from config import Config
from network import ChessNet, FoldedNet
from trainer import load_checkpoint


class OnnxNet(nn.Module):
    """Ban NCHW thuan cua FoldedNet (khong channels_last) de export ONNX sach."""

    def __init__(self, folded: FoldedNet):
        super().__init__()
        # Sao chep buffer cua FoldedNet
        self.f = folded

    def forward(self, x: torch.Tensor):
        f = self.f
        h = F.relu(F.conv2d(x, f.in_w, f.in_b, padding=1))
        for i in range(f.n_blocks):
            W1 = getattr(f, f"b{i}_c1_w"); b1 = getattr(f, f"b{i}_c1_b")
            W2 = getattr(f, f"b{i}_c2_w"); b2 = getattr(f, f"b{i}_c2_b")
            y = F.relu(F.conv2d(h, W1, b1, padding=1))
            y = F.conv2d(y, W2, b2, padding=1)
            h = F.relu(y + h)
        p = F.relu(F.conv2d(h, f.pol_c_w, f.pol_c_b))
        p = F.linear(p.flatten(1), f.pol_w, f.pol_b)
        v = F.relu(F.conv2d(h, f.val_c_w, f.val_c_b))
        v = F.relu(F.linear(v.flatten(1), f.val_w1, f.val_b1))
        v = torch.tanh(F.linear(v, f.val_w2, f.val_b2))
        return p, v


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(root, "checkpoints", "sf_distill_best.pt"))
    ap.add_argument("--config-from", default=os.path.join(root, "checkpoints", "boost_full.pt"))
    ap.add_argument("--output", default=os.path.join(root, "android", "app", "src", "main", "assets", "model.onnx"))
    ap.add_argument("--batches", default="1,8", help="cac batch tinh can export, vd 1,8")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ck = torch.load(args.config_from, map_location="cpu", weights_only=False)
    cfg = Config(**ck["config"])
    if cfg.history != 1:
        raise SystemExit(f"history=={cfg.history} chua ho tro")
    model = ChessNet(cfg)
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    model.load_state_dict(sd)
    model.eval()

    folded = FoldedNet(model).eval()
    net = OnnxNet(folded).eval()
    planes = planes_count(bool(cfg.extended_state))
    dummy = torch.zeros(1, planes, 8, 8, dtype=torch.float32)

    with torch.no_grad():
        p_ref, v_ref = net(dummy)
    print(f"params={sum(p.numel() for p in model.parameters()):,} planes={planes} "
          f"ref value={float(v_ref.item()):.6f}", flush=True)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    batches = [int(x) for x in str(args.batches).split(",") if x.strip()]
    for b in batches:
        if b == 1:
            out_path = args.output
        else:
            out_path = os.path.join(out_dir, f"model_b{b}.onnx")
        dinp = torch.zeros(b, planes, 8, 8, dtype=torch.float32)
        with torch.no_grad():
            net(dinp)  # warm/channels_last cache cho shape nay
        torch.onnx.export(
            net, dinp, out_path,
            input_names=["input"],
            output_names=["logits", "value"],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"exported B={b} {out_path} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
