"""Lượng tử hóa model.onnx -> model_int8.onnx (QDQ int8, static, per-channel).

- Hiệu chuẩn bằng các thế cờ thật lấy từ dataset jsonl (FEN).
- Mặc định chỉ lượng tử Conv (phần tính toán nặng nhất), giữ Gemm fp32 để
  policy logits / value head không lệch nhiều.
- Dùng: python quantize_onnx.py [--ops Conv,Gemm] [--out ...]
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
    QuantizationMode, quantize_static,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

import chess
from chess_game import encode_board

DATA_GLOBS = [
    r"C:\Users\lap\AppData\Local\Temp\opencode\uploads\**\tribui27_dataset.jsonl",
    r"C:\Users\lap\AppData\Local\Temp\opencode\uploads\**\peer_dataset.jsonl",
    r"C:\Users\lap\AppData\Local\Temp\opencode\uploads\**\gm_endgames.jsonl",
]


def collect_fens(calib_n: int, seed: int = 123):
    fens = []
    rng = random.Random(seed)
    for pat in DATA_GLOBS:
        files = glob.glob(pat, recursive=True)
        if not files:
            continue
        with open(files[0], encoding="utf-8") as f:
            lines = f.readlines()
        step = max(1, len(lines) // max(1, calib_n // 3))
        for line in lines[::step][: calib_n // 3 + 10]:
            import json
            try:
                fen = json.loads(line)["fen"]
                fens.append(fen)
            except Exception:
                pass
    rng.shuffle(fens)
    return fens[:calib_n]


class Reader(CalibrationDataReader):
    def __init__(self, fens):
        self.items = []
        for fen in fens:
            try:
                b = chess.Board(fen)
            except Exception:
                continue
            p = encode_board(b, False, True).astype(np.float32)[None]
            self.items.append({"input": p})
        self.i = 0

    def get_next(self):
        if self.i >= len(self.items):
            return None
        d = self.items[self.i]
        self.i += 1
        return d

    def rewind(self):
        self.i = 0


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(root, "android", "app", "src", "main", "assets", "model.onnx"))
    ap.add_argument("--output", default=os.path.join(root, "android", "app", "src", "main", "assets", "model_int8.onnx"))
    ap.add_argument("--ops", default="Conv", help="comma-separated op types to quantize (Conv or Conv,Gemm)")
    ap.add_argument("--calib", type=int, default=600)
    args = ap.parse_args()

    fens = collect_fens(args.calib)
    print(f"calib fens: {len(fens)}", flush=True)
    ops = [x.strip() for x in args.ops.split(",") if x.strip()]
    quantize_static(
        args.input, args.output, Reader(fens),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=ops,
        calibrate_method=CalibrationMethod.MinMax,
    )
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"quantized {args.output} ({size_mb:.2f} MB), ops={ops}", flush=True)


if __name__ == "__main__":
    main()
