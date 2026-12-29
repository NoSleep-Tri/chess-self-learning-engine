# -*- coding: utf-8 -*-
"""Export a trained BitNet (ternary) ChessNet to a compact 1-bit-ish packed format.

Layout (little-endian) for each layer:
  float32 scales[out_channels]   (ternary absmean * BN fold factor)
  float32 bias[out_channels]     (folded BN bias or linear bias)
  2-bit packed weights           (row-major, q in {-1,0,+1} -> codes 0,1,2;
                                  4 weights per byte, low bits first)

The file is self-describing with a tiny header:
  magic  b"BNT1" | int32 n_layers | per layer: int32 out_c, int32 in_c,
  int32 k (1 or 3), float32 eps? (not needed), then scales, bias, packed q.

Usage:
  python export_bitnet.py --checkpoint checkpoints/bitnet_10m_best.pt
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\lap\Desktop\chess")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

from config import Config
from network import ChessNet, FoldedNet


def pack_2bit(q: np.ndarray) -> bytes:
    """q in {-1,0,1} int8 flatten -> codes 0,1,2 packed 4 per byte."""
    flat = q.reshape(-1).astype(np.int8)
    codes = np.where(flat < 0, 0, np.where(flat == 0, 1, 2)).astype(np.uint8)
    if codes.size % 4:
        pad = 4 - codes.size % 4
        codes = np.concatenate([codes, np.full(pad, 1, np.uint8)])
    c = codes.reshape(-1, 4)
    packed = (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).astype(np.uint8)
    return packed.tobytes()


def unpack_2bit(data: bytes, n: int) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int16)
    vals = np.empty((arr.size, 4), dtype=np.int16)
    vals[:, 0] = arr & 3
    vals[:, 1] = (arr >> 2) & 3
    vals[:, 2] = (arr >> 4) & 3
    vals[:, 3] = (arr >> 6) & 3
    flat = vals.reshape(-1)[:n]
    out = np.where(flat == 0, -1, np.where(flat == 1, 0, 1)).astype(np.int8)
    return out


def tern_quant(w: torch.Tensor):
    dims = (1, 2, 3) if w.dim() == 4 else (1,)
    w = w.detach().float()
    s = w.abs().mean(dim=dims, keepdim=True).clamp_min(1e-8)
    q = torch.clamp(torch.round(w / s), -1.0, 1.0).to(torch.int8)
    return q.numpy(), s.reshape(-1).numpy().astype(np.float32)


def fold_bn(q, s, bn, conv_bias=None):
    gamma = bn.weight.detach().numpy()
    beta = bn.bias.detach().numpy()
    mean = bn.running_mean.detach().numpy()
    var = bn.running_var.detach().numpy()
    eps = float(bn.eps)
    mul = gamma / np.sqrt(var + eps)
    scale = (s * mul).astype(np.float32)
    bias = (beta - mean * mul).astype(np.float32)
    if conv_bias is not None:
        bias = bias + conv_bias.detach().numpy() * mul
    return q, scale, bias


def collect_layers(model: ChessNet):
    layers = []
    sd = model.state_dict()

    def conv_bn_layer(conv, bn):
        q, s = tern_quant(conv.weight)
        return fold_bn(q, s, bn, conv.bias)

    def linear_layer(lin):
        q, s = tern_quant(lin.weight)
        b = lin.bias.detach().numpy().astype(np.float32)
        return q, s.astype(np.float32), b

    def add(name, q, scale, bias, k):
        out_c = int(q.shape[0])
        in_c = int(q.shape[1])
        layers.append({
            "name": name, "q": q, "scale": scale, "bias": bias,
            "out_c": out_c, "in_c": in_c, "k": k,
        })

    q, sc, b = conv_bn_layer(model.input_conv[0], model.input_conv[1])
    add("input_conv", q, sc, b, 3)
    for i, blk in enumerate(model.blocks):
        q, sc, b = conv_bn_layer(blk.conv1, blk.bn1)
        add(f"block{i}.conv1", q, sc, b, 3)
        q, sc, b = conv_bn_layer(blk.conv2, blk.bn2)
        add(f"block{i}.conv2", q, sc, b, 3)
    q, sc, b = conv_bn_layer(model.policy_head[0], model.policy_head[1])
    add("policy_conv", q, sc, b, 1)
    q, sc, b = linear_layer(model.policy_head[4])
    add("policy_fc1", q, sc, b, 1)
    if model.policy_hidden > 0:
        q, sc, b = linear_layer(model.policy_head[6])
        add("policy_fc2", q, sc, b, 1)
    q, sc, b = conv_bn_layer(model.value_head[0], model.value_head[1])
    add("value_conv", q, sc, b, 1)
    q, sc, b = linear_layer(model.value_head[4])
    add("value_fc1", q, sc, b, 1)
    q, sc, b = linear_layer(model.value_head[6])
    add("value_fc2", q, sc, b, 1)
    return layers


def write_bin(path, layers):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"BNT1")
        fh.write(struct.pack("<i", len(layers)))
        for L in layers:
            fh.write(struct.pack("<iii", L["out_c"], L["in_c"], L["k"]))
            fh.write(L["scale"].astype("<f4").tobytes())
            fh.write(L["bias"].astype("<f4").tobytes())
            fh.write(pack_2bit(L["q"]))


def build_float_state(layers, model: ChessNet):
    """Reconstruct FoldedNet-like float weights from packed layers for verification."""
    out = {}
    idx = 0
    names = []
    names.append(("in", layers[0]))
    for i in range(len(model.blocks)):
        names.append((f"b{i}_c1", layers[1 + 2 * i]))
        names.append((f"b{i}_c2", layers[2 + 2 * i]))
    base = 1 + 2 * len(model.blocks)
    names += [("pol_c", layers[base]), ("pol1", layers[base + 1])]
    if model.policy_hidden > 0:
        names.append(("pol2", layers[base + 2]))
        base += 1
    names += [("val_c", layers[base + 2]), ("val1", layers[base + 3]),
              ("val2", layers[base + 4])]
    for name, L in names:
        q = L["q"].astype(np.float32)
        sc = L["scale"].astype(np.float32)
        is_conv = L["k"] == 3 or name.endswith("_c")
        if is_conv:
            w = q * sc.reshape((-1, 1, 1, 1))
        else:
            w = q.reshape(q.shape[0], -1) * sc.reshape((-1, 1))
        out[name + "_w"] = torch.from_numpy(w)
        out[name + "_b"] = torch.from_numpy(L["bias"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=r"C:\Users\lap\Desktop\chess\checkpoints\bitnet_10m_best.pt")
    ap.add_argument("--out-bin", default=r"C:\Users\lap\Desktop\chess\android\app\src\main\assets\bitnet_10m.bin")
    ap.add_argument("--out-packed", default=r"C:\Users\lap\Desktop\chess\checkpoints\bitnet_10m_packed.pt")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config(**ck["config"])
    if not getattr(cfg, "bitnet", False):
        raise SystemExit("checkpoint khong phai bitnet")
    model = ChessNet(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    layers = collect_layers(model)
    total_weights = sum(L["q"].size for L in layers)
    write_bin(args.out_bin, layers)
    pack_bytes = os.path.getsize(args.out_bin)
    print(f"packed {len(layers)} layers | {total_weights:,} weights | params {n_params:,}")
    print(f"bin: {args.out_bin} ({pack_bytes:,} bytes = {pack_bytes/1024/1024:.2f} MB)")
    print(f"bits/weight nominal float params: {pack_bytes*8/n_params:.3f}")
    # save packed checkpoint (q int8 + scales + bias) for python/brain tooling
    packed = {
        "config": asdict(cfg),
        "iteration": int(ck.get("iteration", 0)),
        "n_params": n_params,
        "bin_bytes": pack_bytes,
        "layers": [
            {"name": L["name"], "q": torch.from_numpy(L["q"]),
             "scale": torch.from_numpy(L["scale"]), "bias": torch.from_numpy(L["bias"]),
             "k": L["k"]}
            for L in layers
        ],
    }
    torch.save(packed, args.out_packed)
    print(f"packed ckpt: {args.out_packed}")

    if args.verify:
        folded = FoldedNet(model).eval()
        x = torch.randn(3, 20, 8, 8)
        with torch.no_grad():
            p_ref, v_ref = folded(x)
        # reconstruct via unpacked 2-bit bin round-trip
        data = open(args.out_bin, "rb").read()
        pos = 4
        (nlay,) = struct.unpack_from("<i", data, pos); pos += 4
        layers2 = []
        for _ in range(nlay):
            out_c, in_c, k = struct.unpack_from("<iii", data, pos); pos += 12
            sc = np.frombuffer(data, dtype="<f4", count=out_c, offset=pos); pos += out_c * 4
            bi = np.frombuffer(data, dtype="<f4", count=out_c, offset=pos); pos += out_c * 4
            n = out_c * in_c * k * k
            nbytes = (n + 3) // 4
            q = unpack_2bit(data[pos:pos + nbytes], n).reshape(out_c, in_c, k, k)
            pos += nbytes
            layers2.append({"q": q, "scale": sc.copy(), "bias": bi.copy(), "k": k})
        st = build_float_state(layers2, model)
        # monkey forward with FoldedNet buffers
        import torch.nn.functional as F
        with torch.no_grad():
            xc = x.to(memory_format=torch.channels_last)
            h = F.relu(F.conv2d(xc, st["in_w"], st["in_b"], padding=1))
            for i in range(len(model.blocks)):
                y = F.relu(F.conv2d(h, st[f"b{i}_c1_w"], st[f"b{i}_c1_b"], padding=1))
                y = F.conv2d(y, st[f"b{i}_c2_w"], st[f"b{i}_c2_b"], padding=1)
                h = F.relu(h + y)
            p = F.relu(F.conv2d(h, st["pol_c_w"], st["pol_c_b"]))
            p = F.linear(p.flatten(1), st["pol1_w"], st["pol1_b"])
            if model.policy_hidden > 0:
                p = F.linear(F.relu(p), st["pol2_w"], st["pol2_b"])
            v = F.relu(F.conv2d(h, st["val_c_w"], st["val_c_b"]))
            v = F.relu(F.linear(v.flatten(1), st["val1_w"], st["val1_b"]))
            v = torch.tanh(F.linear(v, st["val2_w"], st["val2_b"])).squeeze(-1)
        print(f"verify max|dP|={float((p-p_ref).abs().max()):.2e} "
              f"max|dV|={float((v-v_ref).abs().max()):.2e} "
              f"v_ref[:3]={[round(float(z),5) for z in v_ref[:3]]}")


if __name__ == "__main__":
    main()
