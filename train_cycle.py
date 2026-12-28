"""Chu trình huấn luyện TỔNG HỢP: RL + thầy + neo supervised + refresh quân lực.

PHÂN TÍCH 5 NGUYÊN NHÂN GỐC (số đo thực tế):

  1. Policy drift: RL chỉ train trên buffer self-play (mục tiêu MCTS nông,
     nhãn mềm) -> top-1 trên data người 53.4% -> 15.8% sau ~50 iteration.
     => NEO SUPERVISED: mỗi iteration train thêm 1 epoch trên lát data thật
        (kèm mirror) -> chính sách không bị trôi khỏi nước đi hay của người.
  2. Value head mờ chu kỳ (~30-40 iter): nhãn value trong buffer toàn kết
     quả ván self-play yếu, không có bài "thiếu hậu = gần như thua".
        => LIỀU QUÂN LỰC: mỗi iteration 1 epoch vị trí tổng hợp (value
           gradient = 0 với policy vì nhãn policy = 0) + mỗi `material-every`
           iteration refresh value-head-only lớn.
  3. Search nông: MCTS 40 lượt ~1-2 nước -> không thấy hậu bị ăn, không
     đoán nước đối thủ. => chạy với --num-simulations 100 (và brain.html
     có tùy chọn 160/320).
  4. Không tăng cường data: cờ vua đối xứng ngang nhưng không dùng mirror
     => mỗi vị trí có 2 dạng (gấp đôi data, chống overfit bên trái).
  5. Thầy depth 12/PV 10 ngắn -> kế hoạch 10 nước. => depth 16/PV 14.

Vòng lặp mỗi iteration:
  1. Self-play N ván (MCTS `--num-simulations`) + thầy Stockfish chấm PV.
  2. Train trên replay buffer (RL thuần, lr decay).
  3. NEO: lát `anchor-size` data thật + bản mirror, `anchor-epochs` epoch.
  4. LIỀU: `material-dose` vị trí tổng hợp (xoay vòng pool).
  5. Cứ `material-every` iteration: refresh value-head-only lớn.
  6. Đánh giá: top-1 trên `eval-size` data thật + 9 thế quân lực -> cảnh báo.
  7. Lưu checkpoint (latest/best/snapshot).

Xoay vòng (`anchor-size` mỗi iteration) phủ toàn bộ pool sau
ceil(pool/anchor-size) iteration -> không cần pass toàn bộ (tránh nhân
đôi RAM trên máy 8GB).

Ví dụ:

    python train_cycle.py --resume-from checkpoints/latest.pt --save-buffer \
        --data tribui.jsonl peer.jsonl gm_endgames.jsonl \
        --num-simulations 100 --games-per-iteration 6 \
        --teacher-stockfish stockfish/stockfish.exe --teacher-every 1 \
        --teacher-positions 96 --teacher-repeat 2 \
        --teacher-depth 16 --teacher-pv-moves 14
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
import time

import chess
import numpy as np
import torch
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from chess_game import (POLICY_SIZE, board_to_input, index_to_move,
                        move_to_index)
from config import Config
from network import ChessNet
from self_play import play_game
from teacher import run_teacher_phase
from trainer import (ReplayBuffer, current_lr, example_legal_indices,
                     load_checkpoint, train_epochs, _stack_planes)
from train import log, prune_snapshots, safe_save
from train_dataset import evaluate, fmt, generate_material, load_jsonl


# ---------------------------------------------------------------------------
# Mirror (đối xứng ngang): nhân đôi data, giá trị value giữ nguyên
# ---------------------------------------------------------------------------
def mirror_fen(fen: str) -> str:
    """Lật bàn cờ theo trục trái-phải (a <-> h, e.p. đổi cột).

    Lưu ý bất đối xứng THẬT của cờ vua: lật ngang đẩy vua e1 -> d1, mà luật
    chuẩn chỉ cho vua trên e1/e8 nhập thành -> vị trí lật LUÔN mất quyền nhập
    thành (nếu có). Xoá quyền: vị trí vẫn hợp lệ, input (kênh extended_state)
    ghi đúng "không quyền", nhãn value/policy của nước không nhập thành vẫn
    đúng y chang; nước data là nhập thành sẽ bị loại ở mirror_sample vì không
    còn hợp lệ trên vị trí lật.
    """
    p = fen.split()
    # Đảo từng hàng (cột a<->h) — GIỮ NGUYÊN thứ tự hàng (h8 vẫn ở trên)
    p[0] = "/".join(row[::-1] for row in p[0].split("/"))
    if len(p) > 2:
        p[2] = "-"  # quyền nhập thành không đối xứng ngang (vua e1->d1)
    if len(p) > 3 and p[3] != "-":
        p[3] = chr(ord("a") + 7 - (ord(p[3][0]) - ord("a"))) + p[3][1]
    return " ".join(p)


def mirror_sample(sample, fen: str, config):
    """Lật 1 ví trí thật: (planes, policy, value, legal) -> bản mirror.

    Nước đi lấy từ policy (one-hot) -> lật ô đi/đến (sq ^ 7) -> tính lại
    chỉ số trên bàn mirror. Value theo bên đi, lật không đổi bên đi -> giữ.
    Trả về None nếu lật ra vị trí bất hợp lệ (hiếm, chỉ bỏ qua).
    """
    planes, policy, value, legal = sample
    try:
        orig = chess.Board(fen)
        mb = chess.Board(mirror_fen(fen))
        if int(mb.status()) != 0:
            return None
        idx = int(policy) if np.ndim(policy) == 0 \
            else int(np.argmax(policy))
        mv = index_to_move(idx, orig)
        if mv is None:
            return None
        mmv = chess.Move(mv.from_square ^ 7, mv.to_square ^ 7, mv.promotion)
        if mmv not in mb.legal_moves:
            return None
    except Exception:
        return None
    mplanes = board_to_input(mb, [], config.history,
                             config.use_repetition_plane,
                             config.extended_state)
    mpolicy = np.int32(move_to_index(mmv, mb))  # sparse như data gốc
    mlegal = np.array([move_to_index(m, mb) for m in mb.legal_moves],
                      dtype=np.int64)
    return (mplanes, mpolicy, value, mlegal)


# ---------------------------------------------------------------------------
# 9 thế quân lực để theo dõi value head không bị mờ
# ---------------------------------------------------------------------------
PROBES = [
    ("can bang",       "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0),
    ("Trang thieu hou", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1", -1),
    ("Den thieu hou",  "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 1),
    # XE: rank1 = quân Trang, rank8 = quân Đen. Bản cũ ĐẢO 2 FEN này nên
    # model "sai" 47 lần oan — thực ra nó đúng (+0.65 Đen thiếu xe,
    # -0.73 Trang thiếu xe). Castling sửa theo quân còn lại: FEN cũ có
    # status=INVALID_CASTLING(256) vì giữ KQkq khi xe đã bị gỡ.
    ("Trang thieu xe", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1", -1),
    ("Den thieu xe",   "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQk - 0 1", 1),
    ("Trang thieu tot", "rnbqkbnr/pppppppp/8/8/8/8/1PPPPPPP/RNBQKBNR w KQkq - 0 1", -1),
    ("Den thieu tot",  "rnbqkbnr/1ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 1),
    ("Trang thieu ma", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w KQkq - 0 1", -1),
    ("Den thieu ma",   "rn1qkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 1),
]


@torch.no_grad()
def probe_values(model, config) -> list:
    model.eval()
    xs = [board_to_input(chess.Board(fen), [], config.history,
                         config.use_repetition_plane, config.extended_state)
          for _, fen, _ in PROBES]
    _, v = model(torch.from_numpy(np.stack(xs)).float())
    return [float(x) for x in v.view(-1).numpy()]


def check_probes(vals: list) -> tuple:
    """Trả về (sai_lớn, chi_tiet_str): sai_lớn = số thế Q/R sai chiều."""
    wrong_big = wrong_all = 0
    parts = []
    for (name, _, exp), v in zip(PROBES, vals):
        if exp == 0:
            bad = abs(v) > 0.15
        else:
            bad = (v > 0) != (exp > 0)
        if bad:
            wrong_all += 1
            if "hou" in name or "xe" in name:
                wrong_big += 1
        parts.append(f"{name}={v:+.2f}{'x' if bad else ''}")
    return wrong_big, wrong_all, " | ".join(parts)


# ---------------------------------------------------------------------------
# Fit dùng chung 1 optimizer (giữ trạng thái Adam), tự đảo requires_grad
# ---------------------------------------------------------------------------
def fit(model, opt, config, samples, epochs, lr, batch_size,
        value_only: bool = False, tag: str = "",
        value_weight: float | None = None) -> dict:
    if value_only:
        # Đóng băng trunk + policy: BN phải eval mode nếu không running
        # stats của trunk vẫn bị cập nhật -> drift feature.
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("value_head")
        model.eval()
    else:
        for p in model.parameters():
            p.requires_grad = True
        model.train()
    # Xoá gradient cũ: param đóng băng có grad đọng từ step RL trước đó,
    # nếu không Adam sẽ cập nhật chúng bằng gradient MẠO (stale).
    for p in model.parameters():
        p.grad = None
    old_lrs = [g["lr"] for g in opt.param_groups]
    for g in opt.param_groups:
        g["lr"] = lr
    # Làm mềm nhãn value như train_dataset/train_epochs (±1 -> ±0.9)
    scale = float(getattr(config, "value_label_scale", 1.0))
    vw = (float(getattr(config, "value_loss_weight", 1.0))
          if value_weight is None else float(value_weight))
    think_steps = max(1, int(getattr(config, "think_steps", 1)))
    think_prob = float(getattr(config, "think_prob", 0.0))
    device = next(model.parameters()).device

    # ---- tiền xử lý MỘT LẦN cho toàn bộ epochs (thay vì mỗi batch) -------
    planes_all = _stack_planes(samples, device)          # (N,C,8,8) f32
    target_v_all = torch.tensor([float(e[2]) * scale for e in samples],
                                dtype=torch.float32, device=device)
    if value_only:
        # CACHE feature trunk: model.eval() -> BN đóng stats, trunk thuần
        # deterministic -> forward MỘT LẦN, train value_head trên feature
        # trong mọi epoch. Refresh 32k vị trí x 30 epoch: ~900s -> ~50s.
        chunks = []
        with torch.no_grad():
            for s in range(0, len(samples), 512):
                chunks.append(model.blocks(model.input_conv(
                    planes_all[s:s + 512])))
        feats_all = torch.cat(chunks)
        del planes_all, chunks
    else:
        # nhãn policy: sparse int HOẶC one-hot dense -> chỉ số nước
        # (dense: argmax — đúng như bản cũ dựng one-hot tại argmax)
        tgt = torch.empty(len(samples), dtype=torch.long, device=device)
        tgt_list = []
        for i, e in enumerate(samples):
            raw = e[1]
            if np.ndim(raw) == 0:
                pidx = int(raw)
            else:
                pidx = int(np.argmax(raw)) if np.any(raw) else -1
            tgt[i] = pidx
            tgt_list.append(pidx)
        tgt_mask = (tgt >= 0).float()
        ext = bool(getattr(config, "extended_state", False))
        hist = int(getattr(config, "history", 1))
        legal_all = [example_legal_indices(e, ext, hist) for e in samples]

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "steps": 0}
    # idx tạo MỘT LẦN ngoài vòng epoch — trùng y bản cũ (shuffle in-place
    # trên list đã hoán vị -> chuỗi hoán vị giống hệt khi seed giống nhau)
    idx = list(range(len(samples)))
    for ep in range(epochs):
        random.shuffle(idx)
        idx_t = torch.tensor(idx, dtype=torch.long, device=device)
        ep_p = ep_v = 0.0
        steps = 0
        for s in range(0, len(idx), batch_size):
            sel = idx_t[s:s + batch_size]
            if sel.numel() < 2:
                continue
            if value_only:
                # trunk + policy đóng băng -> chỉ value_head, policy = 0
                value = model.value_head(feats_all[sel]).squeeze(-1)
                lp_t = torch.zeros((), device=device)
                lv_t = ((value - target_v_all[sel]) ** 2).mean()
            else:
                # "Nghi lap": ty le think_prob chay K-pass (K=1 = ban cu)
                think = think_steps if (think_steps > 1 and think_prob > 0
                                        and random.random() < think_prob) else 1
                logits, value = model(planes_all[sel], think=think)
                # CE CHỈ trên nước hợp lệ (trước đây 4672 -> top-1 kẹt ~39%
                # dù RL/anchor train loss giảm; xem đợt boost 52.7%).
                # Dòng policy=-1 (dose) vẫn tính nhưng ×0 như cũ.
                sel_list = sel.tolist()
                mask_np = np.zeros((len(sel_list), POLICY_SIZE), dtype=np.bool_)
                for r, i in enumerate(sel_list):
                    ti = tgt_list[i]
                    li = legal_all[i]
                    if li is None or li.size == 0:
                        mask_np[r] = True
                    else:
                        mask_np[r, li] = True
                    if ti >= 0:
                        mask_np[r, ti] = True
                legal_mask = torch.from_numpy(mask_np).to(device)
                logits = logits.masked_fill(~legal_mask, -1e9)
                # cross_entropy * mask / B == one-hot CE cũ: dòng skip
                # (mask=0) đóng góp 0 nhưng vẫn nằm trong mẫu số B — giữ
                # đúng chuẩn hóa (và gradient) của bản cũ.
                ce = F.cross_entropy(logits, tgt[sel].clamp(min=0),
                                     reduction="none")
                lp_t = (ce * tgt_mask[sel]).sum() / sel.numel()
                lv_t = vw * ((value.view(-1) - target_v_all[sel]) ** 2).mean()
            opt.zero_grad()
            (lp_t + lv_t).backward()
            opt.step()
            ep_p += lp_t.item() if lp_t.requires_grad else float(lp_t)
            ep_v += lv_t.item() if lv_t.requires_grad else float(lv_t)
            steps += 1
        if tag:
            print(f"  [{tag}] epoch {ep + 1}/{epochs}: "
                  f"policy_loss={ep_p / max(1, steps):.4f} "
                  f"value_loss={ep_v / max(1, steps):.4f} "
                  f"steps={steps}", flush=True)
        stats = {"policy_loss": ep_p / max(1, steps),
                 "value_loss": ep_v / max(1, steps), "steps": steps}
    # khôi phục: mọi param trainable lại, lr cũ của optimizer RL
    for p in model.parameters():
        p.requires_grad = True
    for g, v in zip(opt.param_groups, old_lrs):
        g["lr"] = v
    model.train()
    return stats


def rotate(pool, ptr: int, n: int) -> tuple:
    """Lấy n phần tử xoay vòng từ pool, trả về (danh_sach, ptr_moi)."""
    m = len(pool)
    n = min(n, m)
    out = [pool[(ptr + i) % m] for i in range(n)]
    return out, (ptr + n) % m


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Chu trình huấn luyện tổng hợp (RL + neo + quân lực)")
    ap.add_argument("--data", required=True, nargs="+",
                    help="file JSONL data người (fen, move_uci, result)")
    # neo supervised
    ap.add_argument("--anchor-size", type=int, default=16384,
                    help="số vị trí data người mỗi iteration (kèm mirror x2)")
    ap.add_argument("--compile", action="store_true",
                    help="bat torch.compile (inductor CPU) — mac dinh TAT "
                         "(do ben thieu: overhead dispatch Python lon hon "
                         "loi fusion tren i5-8250U, xem A/B 302/271/333ms)")
    ap.add_argument("--anchor-epochs", type=int, default=1)
    ap.add_argument("--anchor-lr-scale", type=float, default=0.5,
                    help="lr neo = lr RL * scale (neo nhẹ, không抢 RL)")
    # liều quân lực
    ap.add_argument("--material-pool", type=int, default=16384,
                    help="pool vị trí tổng hợp tạo 1 lần lúc khởi động")
    ap.add_argument("--material-dose", type=int, default=4096,
                    help="số vị trí quân lực train mỗi iteration")
    ap.add_argument("--material-every", type=int, default=15,
                    help="mỗi N iteration: refresh value-head-only lớn")
    ap.add_argument("--material-refresh-epochs", type=int, default=15)
    ap.add_argument("--material-refresh-size", type=int, default=8000)
    ap.add_argument("--material-refresh-repeat", type=int, default=4)
    # đánh giá
    ap.add_argument("--eval-size", type=int, default=8000,
                    help="số vị trí data người để đo top-1 (cố định)")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--top1-warn", type=float, default=0.40,
                    help="cảnh báo khi top-1 < ngưỡng này")
    # export tự động (0 = tắt)
    ap.add_argument("--auto-export", type=int, default=0,
                    help="mỗi N iteration tự xuất brain.html (0 = tắt)")
    args, remaining = ap.parse_known_args()
    # các flag còn lại thuộc Config (num-simulations, teacher-*, ...)
    sys.argv = [sys.argv[0]] + remaining
    config = Config.from_args()

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # ---- resume ----------------------------------------------------------
    resume_ckpt = None
    if config.resume_from:
        resume_ckpt = load_checkpoint(config.resume_from, config.device)
        saved = Config(**resume_ckpt["config"])
        config.num_channels = saved.num_channels
        config.num_blocks = saved.num_blocks
        config.history = saved.history
        config.extended_state = getattr(saved, "extended_state", False)
    config.to_json(os.path.join(config.checkpoint_dir, "config.json"))

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    torch.set_num_threads(config.num_threads)
    device = torch.device(config.device)
    model = ChessNet(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr,
                                 weight_decay=config.weight_decay)
    buffer = ReplayBuffer(config.replay_buffer_size)
    start_iteration = 0
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        try:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        except Exception as ex:
            # Param count doi khi them reply_head -> state Adam cu khong khop.
            # Khoi tao Adam moi: mat momentum 1 buoc, Adam on lai sau vai tram
            # buoc (nhanh), doi voi viec bot loi train la khong y nghia.
            log(f"optimizer state cu khong khop reply_head "
                f"({ex.__class__.__name__}) -> khoi tao Adam moi", config.log_file)
        buffer.data = deque_from(resume_ckpt["buffer"], config)
        start_iteration = resume_ckpt["iteration"] + 1
        log(f"Tiep tuc tu {config.resume_from} (iteration {start_iteration})",
            config.log_file)

    # ---- JIT torch.compile (inductor CPU): TAT mac dinh (xem --compile) ---
    if args.compile:
        t_c = time.time()
        ok = model.enable_compile()
        log(f"torch.compile: {'BAT' if ok else 'that bai -> eager'} "
            f"(probe {time.time() - t_c:.0f}s)", config.log_file)
    else:
        log("torch.compile: TAT (mac dinh; chi channels_last)", config.log_file)

    # ---- data người + pool quân lực --------------------------------------
    print(f"\n== Data nguoi == ({len(args.data)} file)")
    samples: list = []
    fens: list = []
    for path in args.data:
        s, f = load_jsonl(path, config, sparse=True)
        samples += s
        fens += f
    print(f"  {len(samples)} vi tri hop le (policy sparse: chi so nuoc)")
    if not samples:
        raise SystemExit("khong co data nao!")
    eval_slice = samples[:max(1, min(args.eval_size, len(samples)))]
    # XOA HOA POOL (fix dao top-1): data nap theo thu tu 3 file nen anchor
    # quay vong tuan theo "18 it = 1 vi tri" (301207/16384 ~ 18.4). Eval lay
    # 8000 vi tri DAU pool -> chi duoc neo truc tiep khi anchor quay ve dau
    # (spike 44.2 o 586, 42.8 o 604 = 18 it sau) va bi bo qua totally o giua
    # (day 37-39%). Xao pool 1 lan voi seed cu -> moi slice anchor deu dai
    # dien toan pool (~435 vi tri eval moi it, luon on dinh) -> san phang.
    _order = list(range(len(samples)))
    random.Random(20261226).shuffle(_order)
    samples = [samples[i] for i in _order]
    fens = [fens[i] for i in _order]
    anchor_ptr = 0

    print(f"\n== Pool quan luc ({args.material_pool}) ==")
    mat_pool = generate_material(fens, config, args.material_pool, seed=7)
    # sparse: nhãn policy = 0 -> chỉ số -1 (gradient policy = 0 như cũ)
    mat_pool = [(p, np.int32(-1), v, lg)
                for p, _pol, v, lg in mat_pool]
    print(f"  {len(mat_pool)} vi tri tong hop")
    mat_ptr = 0

    teacher_on = (getattr(config, "teacher_every", 0) > 0
                  and bool(getattr(config, "teacher_stockfish", "")))
    log(f"\nCYCLE: sims={config.num_simulations} games={config.games_per_iteration} "
        f"anchor={args.anchor_size}x{args.anchor_epochs}(mirror, lr x{args.anchor_lr_scale}, pool xao) "
        f"dose={args.material_dose} refresh_moi={args.material_every} it "
        f"teacher_depth={config.teacher_depth} pv={config.teacher_pv_moves} "
        f"reply_w={getattr(config, 'reply_loss_weight', 0)} "
        f"think={getattr(config, 'think_steps', 1)}x{getattr(config, 'think_prob', 0)}",
        config.log_file)

    # ---- smoke test -------------------------------------------------------
    if config.smoke_test:
        log("=== SMOKE TEST (train_cycle) ===", config.log_file)
        examples, info = play_game(model, config)
        buffer.extend(examples)
        st = train_epochs(model, optimizer, buffer, config, start_iteration)
        log(f"Van thu: {info} | train={st}", config.log_file)
        sl, anchor_ptr = rotate(samples, anchor_ptr, min(2048, len(samples)))
        fit(model, optimizer, config, sl, 1,
            config.lr * args.anchor_lr_scale, config.batch_size,
            tag="anchor(smoke)")
        v = probe_values(model, config)
        _, _, detail = check_probes(v)
        log(f"probe: {detail}", config.log_file)
        log("Pipeline OK.", config.log_file)
        return

    # ---- vòng lặp chính ---------------------------------------------------
    iteration = start_iteration
    t_start = time.time()
    try:
        while True:
            if config.max_iterations > 0 and iteration >= config.max_iterations:
                log(f"Dat max_iterations={config.max_iterations}. Dung.",
                    config.log_file)
                break
            t_it = time.time()
            log(f"\n===== ITERATION {iteration} =====", config.log_file)

            # 1) self-play + thầy
            t_sp = time.time()
            all_positions = []
            for g in range(config.games_per_iteration):
                if teacher_on:
                    examples, info, positions = play_game(
                        model, config, collect_positions=True)
                    all_positions.extend(positions)
                else:
                    examples, info = play_game(model, config)
                buffer.extend(examples)
                log(f"  van {g + 1}/{config.games_per_iteration}: {info} "
                    f"| examples={len(examples)} | buffer={len(buffer)}",
                    config.log_file)
            t_sp = time.time() - t_sp          # self-play xong
            t_te0 = time.time()
            if (teacher_on and iteration % config.teacher_every == 0
                    and all_positions):
                tstats = run_teacher_phase(all_positions, buffer, config)
                if tstats:
                    log(f"  teacher: {tstats}", config.log_file)
            t_te = time.time() - t_te0
            t_tr = time.time()

            # 2) RL trên buffer
            st = train_epochs(model, optimizer, buffer, config, iteration)
            log(f"  train(rl): {st}", config.log_file)

            # 3) NEO supervised (data thật + mirror)
            lr = current_lr(config, iteration)
            sl, anchor_ptr = rotate(samples, anchor_ptr, args.anchor_size)
            fs, _ = rotate(fens, (anchor_ptr - len(sl)) % len(fens), len(sl))
            anchor = list(sl)
            n_mir = 0
            for s, f in zip(sl, fs):
                m = mirror_sample(s, f, config)
                if m is not None:
                    anchor.append(m)
                    n_mir += 1
            st_a = fit(model, optimizer, config, anchor, args.anchor_epochs,
                       lr * args.anchor_lr_scale, config.batch_size,
                       tag="anchor")
            log(f"  anchor: {len(sl)} that + {n_mir} mirror | {st_a}",
                config.log_file)

            # 4) LIỀU quân lực (nhãn policy=0 -> gradient policy = 0)
            dose, mat_ptr = rotate(mat_pool, mat_ptr, args.material_dose)
            st_m = fit(model, optimizer, config, dose, 1, lr,
                       config.batch_size, tag="dose", value_weight=1.0)
            log(f"  dose: {len(dose)} vi tri | {st_m}", config.log_file)

            # 5) refresh lớn định kỳ
            if args.material_every > 0 and iteration > 0 and \
                    iteration % args.material_every == 0:
                big = generate_material(fens, config,
                                        args.material_refresh_size,
                                        seed=1000 + iteration)
                big = big * max(1, args.material_refresh_repeat)
                big = [(p, np.int32(-1), v, lg)
                       for p, _pol, v, lg in big]  # sparse, không học policy
                st_r = fit(model, optimizer, config, big,
                           args.material_refresh_epochs, config.lr,
                           config.batch_size, value_only=True,
                           tag="refresh")
                log(f"  refresh quan luc: {len(big)} vi tri | {st_r}",
                    config.log_file)

            # 6) đánh giá
            if iteration % max(1, args.eval_every) == 0:
                r = evaluate(model, eval_slice, config)
                log(f"  eval(data nguoi): {fmt(r)}", config.log_file)
                if r["top1"] < args.top1_warn:
                    log(f"  [CANH BAO] policy drift: top-1 "
                        f"{r['top1'] * 100:.1f}% < {args.top1_warn * 100:.0f}%"
                        f" -> xem lai anchor-size/anchor-epochs",
                        config.log_file)
                pv = probe_values(model, config)
                wb, wa, detail = check_probes(pv)
                log(f"  probe(quan luc): {detail}", config.log_file)
                if wb > 0:
                    log(f"  [CANH BAO] value fade: {wb} the Q/R sai chieu "
                        f"-> tang material-every/giam material-every",
                        config.log_file)

            # 7) lưu checkpoint
            extra = {"best_state": None, "accepted": True}
            latest = os.path.join(config.checkpoint_dir, "latest.pt")
            safe_save(latest, model, optimizer, buffer, config, iteration,
                      extra, essential=True)
            if iteration % config.save_every == 0:
                snap = os.path.join(config.checkpoint_dir,
                                    f"iter_{iteration:05d}.pt")
                if safe_save(snap, model, optimizer, buffer,
                             replace_save_buffer(config), iteration, extra):
                    prune_snapshots(config.checkpoint_dir,
                                    config.max_snapshots)

            # export tự động (tuỳ chọn)
            if args.auto_export > 0 and iteration > 0 and \
                    iteration % args.auto_export == 0:
                try:
                    shutil.copy2(latest,
                                 os.path.join(config.checkpoint_dir,
                                              "_export.pt"))
                    subprocess.run(
                        [sys.executable, "export_html.py",
                         "--checkpoint",
                         os.path.join(config.checkpoint_dir, "_export.pt"),
                         "--output", "brain.html"],
                        check=True, timeout=600)
                    log("  da xuat brain.html (auto)", config.log_file)
                except Exception as exc:
                    log(f"  auto-export loi: {exc}", config.log_file)

            t_total_it = time.time() - t_it
            log(f"  phan doan: self-play {t_sp:.0f}s | teacher {t_te:.0f}s | "
                f"train+eval {time.time() - t_tr:.0f}s", config.log_file)
            log(f"  thoi gian iteration: {t_total_it:.0f}s "
                f"(tong {time.time() - t_start:.0f}s)",
                config.log_file)
            iteration += 1

    except KeyboardInterrupt:
        log("\nNhan Ctrl+C -> lu checkpoint cuoi...", config.log_file)
        safe_save(os.path.join(config.checkpoint_dir, "latest.pt"),
                  model, optimizer, buffer, config, iteration,
                  {"best_state": None, "accepted": True}, essential=True)
        log("Da lu xong.", config.log_file)


def deque_from(buf, config):
    from collections import deque
    return deque(buf, maxlen=config.replay_buffer_size)


def replace_save_buffer(config):
    from dataclasses import replace as _r
    return _r(config, save_buffer=False)


if __name__ == "__main__":
    main()
