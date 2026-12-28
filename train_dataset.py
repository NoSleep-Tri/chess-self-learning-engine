"""Học có giám sát từ dataset ván cờ (JSONL: fen + move_uci + result).

"dựng lại ván cờ rồi chỉ sao cho nước đi tiếp theo giống hệt nước đi trong data":

  - Đọc JSONL -> mỗi dòng = 1 vị trí (FEN) + nước đi đúng (UCI) + kết quả ván.
  - (tuỳ chọn) `--pgn` dựng lại toàn bộ ván từ PGN gốc để đối chiếu JSONL
    có đúng là dựng lại từ các ván đó không.
  - Đánh giá trước khi train: trên TOÀN BỘ dataset, mạng xếp nước đi đúng
    ở top-1 / top-3 / top-5 bao nhiêu % (chỉ so trong các nước hợp lệ).
  - Train CE (policy one-hot đúng nước data) + MSE (value = kết quả ván).
  - Đánh giá lại sau khi train -> so sánh.

Ví dụ:

    python train_dataset.py --pgn path/to/games.pgn --epochs 5

Lưu ý: chạy khi trainer self-play DỪNG (tránh 2 tiến trình giành CPU/ghi
checkpoint cùng lúc). Sau đó tự chơi tiếp từ checkpoint đã train:
    python train.py --resume-from checkpoints/supervised.pt --save-buffer ...
"""
from __future__ import annotations

import argparse
import json
import random
import sys

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from chess_game import board_to_input, material_z, move_to_index
from config import Config
from network import ChessNet
from trainer import load_checkpoint, save_checkpoint


# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------
def load_jsonl(path: str, config, sparse: bool = False) -> tuple:
    """Đọc JSONL -> (samples, fens): samples = list[(planes, policy, value, legal)].

    sparse=True: policy = np.int32(chỉ số nước) thay vì vector one-hot 4672
    (tiết kiệm ~37KB/vị trí -> 301k vị trí chỉ ~1.6GB thay vì ~12GB).
    """
    samples = []
    fens = []
    bad_fen = bad_move = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            try:
                board = chess.Board(rec["fen"])
            except Exception:
                bad_fen += 1
                continue
            try:
                move = chess.Move.from_uci(rec["move_uci"])
            except Exception:
                bad_move += 1
                continue
            if move not in board.legal_moves:
                bad_move += 1
                continue

            # value: kết quả ván quy về bên đang đi (như self_play),
            # NHƯNG hòa trộn với quân lực khi thế lệch rõ — dataset có nhiều
            # ván thắng do HẾT GIỜ (khi đang thua quân) nên nhãn kết quả ván
            # dạy value head "quân lực không quan trọng". Công thức:
            #   w = min(0.7, |material_z|);  value = (1-w)*kq_van + w*quan_luc
            # Thế cân bằng (w=0) giữ nguyên kết quả ván; thế lệch nặng bám
            # quân lực (tin cậy hơn kết quả bullet nhanh).
            res = rec.get("result", "*")
            z = 1 if res == "1-0" else -1 if res == "0-1" else 0
            sign = 1 if board.turn == chess.WHITE else -1
            mz = material_z(board)
            w = min(0.7, abs(mz))
            value = (1 - w) * (sign * z) + w * (sign * mz)

            planes = board_to_input(board, [], config.history,
                                    config.use_repetition_plane,
                                    config.extended_state)
            if sparse:
                policy = np.int32(move_to_index(move, board))
            else:
                policy = np.zeros(4672, dtype=np.float64)
                policy[move_to_index(move, board)] = 1.0
            legal = np.array([move_to_index(mv, board)
                              for mv in board.legal_moves], dtype=np.int64)
            samples.append((planes, policy, value, legal))
            fens.append(rec["fen"])
    if bad_fen or bad_move:
        print(f"  (bỏ qua: {bad_fen} FEN lỗi, {bad_move} nước không hợp lệ)")
    return samples, fens


def generate_material(fens: list, config, n: int, seed: int = 0) -> list:
    """Tạo vị trí TỔNG HỢP có chênh lệch quân lực + nhãn value = quân lực thật.

    "Model không biết giá trị các quân cờ": nhãn value trong dataset toàn là
    kết quả ván cuối (không bao giờ có bài "thiếu hậu = gần như thua"). Ở đây
    mình gỡ 1-4 quân (trừ vua) khỏi vị trí thật -> value = material_z (góc
    nhìn bên đi), policy = vector 0 (CE gradient = 0 -> không ảnh hưởng policy,
    chỉ bồi value head).

    Vị trí phải hợp lệ: đủ vua, không bị chiếu ngược, đúng luật (status OK).
    """
    from chess_game import material_z
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 15:
        tries += 1
        try:
            b = chess.Board(rng.choice(fens))
        except Exception:
            continue
        # gỡ 1-4 quân bất kỳ trừ vua -> tạo chênh lệch cả hai chiều
        piece_sqs = [sq for sq, pc in b.piece_map().items()
                     if pc.piece_type != chess.KING]
        rng.shuffle(piece_sqs)
        for sq in piece_sqs[:rng.randint(1, 4)]:
            b.remove_piece_at(sq)
        # sửa quyền nhập thanh theo quân còn lại (rút kinh nghiệm: gỡ quân
        # không cập nhật castling_rights -> sai luật nếu giữ nguyên)
        b.castling_rights = 0
        b.ep_square = None
        # status() == 0 nghĩa là vị trí hợp lệ (EMPTY = 2048 là cờ sai chứ
        # KHÔNG phải "OK" — so sánh != EMPTY sẽ loại hết, chừng nào bắt 0)
        if int(b.status()) != 0:
            continue
        if b.is_game_over():
            continue
        planes = board_to_input(b, [], config.history,
                                config.use_repetition_plane,
                                config.extended_state)
        sign = 1 if b.turn == chess.WHITE else -1
        policy = np.zeros(4672, dtype=np.float64)  # không học policy
        legal = np.array([move_to_index(mv, b) for mv in b.legal_moves],
                         dtype=np.int64)
        out.append((planes, policy, sign * material_z(b), legal))
    return out


def verify_pgn(pgn_path: str, jsonl_path: str) -> None:
    """Dựng lại mọi ván trong PGN rồi đối chiếu với JSONL."""
    positions = []
    games = 0
    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            games += 1
            board = game.board()
            for mv in game.mainline_moves():
                positions.append((board.fen(), mv.uci()))
                board.push(mv)
    data = set()
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                data.add((rec["fen"], rec["move_uci"]))
    pgn_set = set(positions)
    print(f"PGN : {games} ván, {len(positions)} vị trí ({len(pgn_set)} duy nhất)")
    print(f"JSONL: {len(data)} vị trí duy nhất")
    print(f"JSONL ⊆ PGN : {data <= pgn_set} | thiếu trong JSONL: "
          f"{len(pgn_set - data)} | thừa: {len(data - pgn_set)}")


# ---------------------------------------------------------------------------
# Đánh giá: xếp hạng nước đi đúng trong các nước hợp lệ
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, samples, config, batch_size=512) -> dict:
    """Xếp hạng nước đi đúng CHỈ trong các nước hợp lệ (đúng như engine chơi)."""
    model.eval()
    hits1 = hits3 = hits5 = n = 0
    v_ok = v_n = 0
    v_abs = 0.0
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        planes = torch.from_numpy(np.stack([s[0] for s in batch])).float()
        logits, values = model(planes)
        logits = logits.numpy()
        values = values.numpy().reshape(-1)
        for i, (_, policy, value, legal) in enumerate(batch):
            # policy có thể là one-hot (dense) hoặc np.int32 chỉ số (sparse)
            target = int(policy) if np.ndim(policy) == 0 \
                else int(np.argmax(policy))
            legal_logits = logits[i][legal]
            target_logit = logits[i][target]
            rank = int((legal_logits > target_logit).sum()) + 1
            hits1 += rank == 1
            hits3 += rank <= 3
            hits5 += rank <= 5
            n += 1
            if value != 0:
                pred = 1 if values[i] > 0 else -1
                # nhan value la so THUC (vd +0.74 sau khi tron quan luc):
                # int(0.74) == 0 tung lam moi nhan khac 0 bi tinh SAI -> chi
                # 39.8% "dung dau" gia tao.
                v_ok += pred == (1 if value > 0 else -1)
                v_n += 1
            v_abs += abs(values[i] - value * 0.9)
    return {
        "top1": hits1 / max(1, n),
        "top3": hits3 / max(1, n),
        "top5": hits5 / max(1, n),
        "value_sign": v_ok / max(1, v_n),
        "value_mae": v_abs / max(1, n),
        "n": n,
    }


def train(model, samples, config, epochs, lr, batch_size,
          value_head_only: bool = False) -> dict:
    if value_head_only:
        # Đóng băng trunk + policy: chỉ value_head nhận gradient. BN phải ở
        # eval mode nếu không running stats của trunk vẫn bị cập nhật -> drift.
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("value_head")
        model.eval()
        params = [p for p in model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in params)
        print(f"  (value_head_only: {n_train:,} tham số được train)")
    else:
        model.train()
        params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=config.weight_decay)
    scale = float(getattr(config, "value_label_scale", 1.0))
    vw = float(getattr(config, "value_loss_weight", 1.0))
    idx = list(range(len(samples)))
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "steps": 0}
    for ep in range(epochs):
        random.shuffle(idx)
        ep_p = ep_v = 0.0
        steps = 0
        for s in range(0, len(idx), batch_size):
            batch = [samples[i] for i in idx[s:s + batch_size]]
            if len(batch) < 2:
                continue
            planes = torch.from_numpy(np.stack([e[0] for e in batch])).float()
            target_p = torch.from_numpy(np.stack([e[1] for e in batch])).float()
            target_v = torch.tensor([e[2] * scale for e in batch],
                                    dtype=torch.float32)
            logits, value = model(planes)
            # CE chỉ trên nước hợp lệ (e[3] = mảng legal của data người /
            # quân lực; thiếu thì giữ mask toàn phần như bản cũ)
            mask = torch.zeros_like(target_p, dtype=torch.bool)
            for r, e in enumerate(batch):
                if len(e) > 3 and np.ndim(e[3]) > 0:
                    mask[r, torch.from_numpy(
                        np.asarray(e[3], dtype=np.int64))] = True
                    mask[r] |= target_p[r] > 0
                else:
                    mask[r] = True
            logits = logits.masked_fill(~mask, -1e9)
            lp = -(target_p * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            lv = ((value.view(-1) - target_v) ** 2).mean()
            loss = lp + vw * lv
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_p += lp.item()
            ep_v += lv.item()
            steps += 1
        print(f"  epoch {ep + 1}/{epochs}: policy_loss={ep_p / steps:.4f} "
              f"value_loss={ep_v / steps:.4f} steps={steps}")
        stats = {"policy_loss": ep_p / steps, "value_loss": ep_v / steps,
                 "steps": steps}
    return stats


def fmt(r: dict) -> str:
    return (f"top-1 {r['top1'] * 100:.1f}% | top-3 {r['top3'] * 100:.1f}% "
            f"| top-5 {r['top5'] * 100:.1f}% | value đúng dấu "
            f"{r['value_sign'] * 100:.1f}% | value MAE {r['value_mae']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Học có giám sát từ dataset PGN/JSONL")
    ap.add_argument("--data", required=True, nargs="+",
                    help="file JSONL (fen, move_uci, result) — nhận 1 hoặc "
                         "nhiều file (nhiều file sẽ được gộp)")
    ap.add_argument("--pgn", default=None, help="PGN gốc để đối chiếu (tuỳ chọn)")
    ap.add_argument("--checkpoint", default="checkpoints/latest.pt")
    ap.add_argument("--out", default="checkpoints/supervised.pt")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--material", type=int, default=0,
                    help="số vị trí tổng hợp chênh lệch quân lực để bồi "
                         "value head (khuyến nghị 6000-10000)")
    ap.add_argument("--material-repeat", type=int, default=1,
                    help="nhân bản ví dụ quân lực (×N) để gradient value "
                         "không bị nhãn kết quả ván (±1, nhiều ván thắng "
                         "hết giờ) lấn át")
    ap.add_argument("--material-only", action="store_true",
                    help="train CHỈ trên dữ liệu quân lực (value head học "
                         "thuần giá trị quân, không bị nhãn ván nhiễu kéo; "
                         "dùng rồi chạy pha mixed để hồi phục policy)")
    ap.add_argument("--value-head-only", action="store_true",
                    help="đóng băng trunk + policy_head, chỉ train value_head "
                         "(BN giữ eval mode) -> học quân lực MÀ không làm "
                         "policy/top-1 hay feature bị xáo trộn")
    ap.add_argument("--add-to-buffer", action="store_true",
                    help="nạp ví dụ dataset vào replay buffer của checkpoint")
    args = ap.parse_args()

    if args.pgn:
        print("== Đối chiếu PGN với JSONL ==")
        verify_pgn(args.pgn, args.data)

    ck = load_checkpoint(args.checkpoint)
    config = Config(**ck["config"])
    torch.set_num_threads(config.num_threads)
    model = ChessNet(config)
    model.load_state_dict(ck["model"])
    model.eval()

    print(f"\n== Dữ liệu == ({', '.join(args.data)})")
    samples: list = []
    fens: list = []
    for path in args.data:
        s, f = load_jsonl(path, config)
        samples += s
        fens += f
    print(f"  {len(samples)} vị trí hợp lệ (gộp {len(args.data)} file)")
    n_real = len(samples)
    synth: list = []
    if args.material > 0:
        synth = generate_material(fens, config, args.material)
        synth = synth * max(1, int(args.material_repeat))
        print(f"  + {len(synth)} ví dụ tổng hợp quân lực "
              f"(gỡ 1-4 quân, nhãn value = material_z, "
              f"x{args.material_repeat})")

    print(f"\n== Trước khi train (checkpoint {args.checkpoint}, "
          f"iteration {ck['iteration']}) ==")
    print(" ", fmt(evaluate(model, samples, config)))  # chỉ đánh giá data thật

    print(f"\n== Train {args.epochs} epoch, lr="
          f"{args.lr or config.lr}"
          f"{', MATERIAL ONLY' if args.material_only else ''} ==")
    if args.material_only:
        if not synth:
            raise SystemExit("--material-only can thi --material N")
        train(model, synth, config, args.epochs,
              args.lr or config.lr, args.batch_size,
              value_head_only=args.value_head_only)
    else:
        train(model, samples + synth, config, args.epochs,
              args.lr or config.lr, args.batch_size,
              value_head_only=args.value_head_only)

    print("\n== Sau khi train (data thật; value trên vị trí quân lực ở "
          "diag_material.py) ==")
    print(" ", fmt(evaluate(model, samples, config)))

    if args.add_to_buffer:
        from trainer import ReplayBuffer
        buf = ReplayBuffer(config.replay_buffer_size)
        buf.data.extend(ck.get("buffer", []))
        buf.extend(samples)  # deque maxlen tự giữ bản mới nhất
        ck["buffer"] = list(buf.data)
        print(f"  buffer: {len(ck['buffer'])} ví dụ (kèm dataset)")

    save_checkpoint(args.out, model,
                    torch.optim.Adam(model.parameters()),  # optimizer mới
                    _Buf(ck.get("buffer", [])), config,
                    ck["iteration"], ck.get("extra", {}))
    print(f"Đã lưu {args.out} (iteration {ck['iteration']}). "
          f"Tiếp tục tự chơi: python train.py --resume-from {args.out} "
          f"--save-buffer --teacher-stockfish stockfish/stockfish.exe "
          f"--teacher-every 1 --teacher-positions 96 --teacher-repeat 2")


class _Buf:
    """Bọc list buffer để save_checkpoint nhận (không đụng deque cũ)."""

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)


if __name__ == "__main__":
    main()
