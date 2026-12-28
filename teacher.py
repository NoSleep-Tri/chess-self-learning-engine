"""Thầy Stockfish: chấm bài vị trí self-play -> mạng học bắt chước (imitation).

Mỗi lần gọi thầy (`teacher_every` iteration trong train.py, hoặc chạy tay
`python teacher.py`), Stockfish phân tích `teacher_positions` vị trí lấy từ
các ván self-play vừa chơi:

  - policy target = softmax trên điểm centipawn (temperature `teacher_tau`)
    của `teacher_multipv` nước tốt nhất thầy tìm được
  - value target  = tanh(cp / `teacher_value_scale`) theo bên đang đi
  - CHUỖI PV (`teacher_pv_moves`, mặc định 10): lấy đường tốt nhất thầy
    tìm được và dạy mạng TỪNG vị trí dọc theo đó — policy = one-hot đúng y
    chang nước thầy đi, value = value gốc đổi dấu mỗi nước. Nhờ đó mạng học
    được cả kế hoạch 10 nước chứ không chỉ nước đầu.

Ví dụ cp: ±100 ~ 0.24, ±400 ~ 0.76, chiếu hết/thiếu quân ~ ±1.

Chạy khởi động một mẻ lớn (khuyến nghị sau khi bật thầy lần đầu):

    python teacher.py --positions 600 --games 6
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import deque
from dataclasses import replace

import chess
import chess.engine
import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from chess_game import POLICY_SIZE, board_to_input, encode_board, move_to_index
from config import Config
from network import ChessNet
from self_play import play_game
from trainer import ReplayBuffer, load_checkpoint, save_checkpoint, train_epochs


def open_engine(config) -> chess.engine.SimpleEngine:
    if not config.teacher_stockfish:
        raise ValueError("chua dat teacher_stockfish (duong den exe Stockfish)")
    eng = chess.engine.SimpleEngine.popen_uci(config.teacher_stockfish)
    # 4 luồng + 128MB hash: teacher phase chạy SAU khi self-play xong (CPU
    # rảnh) nên dùng nhiều luồng không tranh chấp; depth 16 + multipv 4 mất
    # ~2.5s/vị trí với 2 luồng -> ~1.5s với 4 luồng.
    eng.configure({"Threads": 4, "Hash": 128})
    return eng


def label_positions(engine, positions, config) -> tuple[list, int, object]:
    """Chấm `positions` (list[(board, planes)]) -> (list example, số ví dụ chuỗi PV, engine).

    Vị trí gốc: policy = softmax trên `teacher_multipv` nước (như cũ).
    Nếu `teacher_pv_moves >= 2`: lấy đường PV tốt nhất của thầy và tạo thêm
    ví dụ cho TỪNG vị trí dọc theo đó — policy = one-hot đúng y chang nước
    thầy đi, value = value gốc đổi dấu sau mỗi nước (đổi bên đang đi).

    **Watchdog:** `Limit(time=30)` vừa giới hạn Stockfish dừng theo thời
    gian, vừa khiến python-chess raise sau ~40s (cơ chế `_timeout_for`:
    SimpleEngine.timeout=10 + limit.time). ĐÃ GẶP THẬT: 1 lần `analyse`
    kẹt 6.5 giờ với `go depth 16` (desync UCI hiếm trên Windows, Stockfish
    4 luồng full CPU không trả bestmove) -> freeze cả vòng huấn luyện.
    Khi analyse raise (timeout/lỗi): quit engine cũ, mở engine mới, bỏ qua
    vị trí đó. Engine trả về có thể KHÁC engine truyền vào ->
    người gọi PHẢI quit engine trong kết quả trả về.
    """
    tau = float(config.teacher_tau)
    vscale = float(config.teacher_value_scale)
    depth = int(config.teacher_depth)
    pv_moves = int(getattr(config, "teacher_pv_moves", 0))
    use_rep = bool(getattr(config, "use_repetition_plane", False))
    ext = bool(getattr(config, "extended_state", False))
    hist = int(getattr(config, "history", 1))
    examples = []
    n_chain = 0
    for board, planes in positions:
        if board.is_game_over():
            continue
        n_legal = len(list(board.legal_moves))
        if n_legal == 0:
            continue
        mpv = max(1, min(int(config.teacher_multipv), n_legal))
        try:
            # time=30: chặn tuyệt đối mọi trường hợp kẹt (xem docstring);
            # bình thường depth 16 xong trong ~2s nên không đổi hành vi.
            infos = engine.analyse(
                board, chess.engine.Limit(depth=depth, time=30.0),
                multipv=mpv)
        except Exception:
            # timeout watchdog / engine hỏng -> thay engine sạch, bỏ vị trí này
            try:
                engine.quit()
            except Exception:
                pass
            try:
                engine = open_engine(config)
            except Exception:
                break  # không mở được nữa -> dừng mẻ này
            continue
        if isinstance(infos, dict):
            infos = [infos]

        scored = []
        for info in infos:
            pv = info.get("pv") or []
            if not pv:
                continue
            mv = pv[0]
            if mv not in board.legal_moves:
                continue
            cp = info["score"].white().score(mate_score=10000)
            if cp is None:
                continue
            scored.append((mv, cp))
        if not scored:
            continue

        # cp quy về góc nhìn bên đang đi (đúng quy ước value của buffer)
        stm = 1.0 if board.turn == chess.WHITE else -1.0
        cps = np.array([c for _, c in scored], dtype=np.float64) * stm
        w = np.exp((cps - cps.max()) / tau)
        w /= w.sum()
        policy = np.zeros(POLICY_SIZE, dtype=np.float64)
        for (mv, _), wi in zip(scored, w):
            policy[move_to_index(mv, board)] += wi
        value = float(np.tanh(cps.max() / vscale))
        legal_root = np.asarray([move_to_index(m, board)
                                 for m in board.legal_moves], dtype=np.int64)
        examples.append((planes, policy, value, legal_root))
        root_i = len(examples) - 1  # root co the nhan reply = nuoc dau tien cua PV

        # ---- Chuỗi PV: mạng học ĐÚNG Y CHANG N nước tiếp theo của thầy ----
        if pv_moves >= 2:
            best_pv = None
            for info in infos:  # infos[0] = multipv 1 = đường tốt nhất
                pv = info.get("pv") or []
                if pv and pv[0] in board.legal_moves:
                    best_pv = pv
                    break
            if best_pv:
                b2 = board.copy()
                if best_pv[0] not in b2.legal_moves:
                    best_pv = None
                else:
                    b2.push(best_pv[0])
                if best_pv:
                    # raw = lịch sử TRƯỚC vị trí b2 hiện tại (board_to_input
                    # tự append position hiện tại -> không được để trùng)
                    raw = [encode_board(board, use_rep, ext)]
                    chain = []
                    for idx in range(1, min(pv_moves, len(best_pv))):
                        mv = best_pv[idx]
                        if b2.is_game_over() or mv not in b2.legal_moves:
                            break
                        planes_k = board_to_input(b2, raw, hist, use_rep, ext)
                        pol = np.zeros(POLICY_SIZE, dtype=np.float64)
                        pol[move_to_index(mv, b2)] = 1.0  # y chang nước thầy đi
                        val_k = value if idx % 2 == 0 else -value  # đổi bên -> đổi dấu
                        legal_k = np.asarray([move_to_index(m, b2)
                                              for m in b2.legal_moves],
                                             dtype=np.int64)
                        chain.append((planes_k, pol, val_k, legal_k))
                        raw.append(encode_board(b2, use_rep, ext))
                        b2.push(mv)
                    # ---- Label "nuoc TRA LOI" (dau suy nghi reply_head) ----
                    # Vi tri o ply t duoc nhan nuoc doi thu se di ply t+1:
                    # = argmax policy cua vi tri KE SAU trong chuoi.
                    for j, item in enumerate(chain):
                        if j + 1 < len(chain):
                            rep = int(np.argmax(chain[j + 1][1]))
                            examples.append(item + (rep,))
                        else:
                            examples.append(item)  # cuoi chuoi -> khong biet reply
                        n_chain += 1
                    if chain:
                        # root tra loi = nuoc dau tien doi thu di (chain[0])
                        examples[root_i] = examples[root_i] + (
                            int(np.argmax(chain[0][1])),)
    return examples, n_chain, engine


def run_teacher_phase(positions, buffer: ReplayBuffer, config) -> dict | None:
    """Lấy mẫu vị trí, nhờ thầy chấm, nạp vào buffer. Trả về stats (None nếu tắt)."""
    if not positions or not getattr(config, "teacher_stockfish", ""):
        return None
    k = min(int(config.teacher_positions), len(positions))
    sample = random.sample(positions, k)
    engine = open_engine(config)
    try:
        examples, n_chain, engine = label_positions(engine, sample, config)
    finally:
        try:
            engine.quit()  # quit engine TRẢ VỀ (có thể đã thay trong label)
        except Exception:
            pass
    if not examples:
        return None
    buffer.extend(examples * max(1, int(getattr(config, "teacher_repeat", 1))))
    return {"cham": len(examples), "of": k, "pv": n_chain,
            "depth": config.teacher_depth, "multipv": config.teacher_multipv,
            "xN": max(1, int(getattr(config, "teacher_repeat", 1)))}


def _harvest(model, config, games: int, sims: int) -> list:
    """Chơi nhanh `games` ván để thu vị trí (board, planes) cho thầy chấm."""
    fast = replace(config, num_simulations=sims)
    out = []
    for _ in range(games):
        _ex, _info, positions = play_game(model, fast, collect_positions=True)
        out.extend(positions)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Thầy Stockfish chấm mẻ lớn")
    ap.add_argument("--checkpoint", default="checkpoints/latest.pt")
    ap.add_argument("--positions", type=int, default=600,
                    help="số vị trí tối đa thầy chấm (mặc định 600)")
    ap.add_argument("--games", type=int, default=6,
                    help="số ván self-play nhanh để thu vị trí (mặc định 6)")
    ap.add_argument("--sims", type=int, default=15,
                    help="số simulate/ván thu thập (mặc định 15, cho nhanh)")
    ap.add_argument("--epochs", type=int, default=2,
                    help="epoch train sau khi nạp dữ liệu thầy (mặc định 2)")
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--multipv", type=int, default=None)
    ap.add_argument("--repeat", type=int, default=None,
                    help="nhân bản ví dụ thầy (tăng trọng số học bắt chước)")
    ap.add_argument("--pv-moves", type=int, default=None,
                    help="thầy chấm cả chuỗi N nước đầu của PV "
                         "(mạng học y chang từng nước; 0 = chỉ nước đầu)")
    args = ap.parse_args()

    ck = load_checkpoint(args.checkpoint)
    config = Config(**ck["config"])
    if not config.teacher_stockfish:
        config.teacher_stockfish = "stockfish/stockfish.exe"
    if args.depth is not None:
        config.teacher_depth = args.depth
    if args.multipv is not None:
        config.teacher_multipv = args.multipv
    if args.repeat is not None:
        config.teacher_repeat = args.repeat
    if args.pv_moves is not None:
        config.teacher_pv_moves = args.pv_moves

    torch.set_num_threads(config.num_threads)
    model = ChessNet(config)
    model.load_state_dict(ck["model"])
    model.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr,
                                 weight_decay=config.weight_decay)
    optimizer.load_state_dict(ck["optimizer"])
    buffer = ReplayBuffer(config.replay_buffer_size)
    buffer.data = deque(ck["buffer"], maxlen=config.replay_buffer_size)

    print(f"Checkpoint {args.checkpoint} (iteration {ck['iteration']}) | "
          f"buffer {len(buffer)} | thầy depth {config.teacher_depth}, "
          f"multipv {config.teacher_multipv}")

    print(f"Dang choi {args.games} van thu vi tri (sims={args.sims})...")
    positions = _harvest(model, config, args.games, args.sims)
    print(f"  thu duoc {len(positions)} vi tri")

    print(f"Thay Stockfish cham toi {args.positions} vi tri...")
    k = min(args.positions, len(positions))
    engine = open_engine(config)
    try:
        examples, n_chain, engine = label_positions(
            engine, random.sample(positions, k), config)
    finally:
        try:
            engine.quit()
        except Exception:
            pass
    buffer.extend(examples * max(1, int(config.teacher_repeat)))
    print(f"  da cham {len(examples)}/{k} vi tri (x{config.teacher_repeat}, "
          f"trong do {n_chain} vi tri chuoi PV {config.teacher_pv_moves} nuoc) "
          f"-> buffer {len(buffer)}")

    stats = train_epochs(model, optimizer, buffer, config, ck["iteration"])
    print("  train:", stats)

    save_checkpoint(args.checkpoint, model, optimizer, buffer, config,
                    ck["iteration"], ck.get("extra", {}))
    print(f"Da luu {args.checkpoint}. Chay tiep: python train.py "
          f"--resume-from {args.checkpoint} --save-buffer "
          f"--teacher-stockfish {config.teacher_stockfish} "
          f"--teacher-every 3 --teacher-positions 64")


if __name__ == "__main__":
    main()
