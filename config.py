"""Cấu hình trung tâm cho engine tự học.

Mọi hyperparameter đều nằm ở đây và có thể ghi đè qua command-line
khi chạy `train.py` (xem `Config.from_args`).
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, fields


@dataclass
class Config:
    # ---- Mạng neural ----------------------------------------------------
    num_channels: int = 32          # số filter của các block residual
    num_blocks: int = 3             # số block residual
    history: int = 1                # số vị trí trong quá khứ đưa vào input (H)
                                    # input có 14 * history kênh
    use_repetition_plane: bool = False  # kênh "lặp nước" (tốn CPU, mặc định tắt)
    extended_state: bool = False        # True = thêm 4 kênh nhập thành + 1 kênh en passant
                                        # (input 19 kênh thay vì 14; cần huấn luyện lại từ đầu)
    bitnet: bool = False                # 1-bit (ternary BitNet b1.58) QAT: trong so Conv/Linear
                                        # luong tu hoa {-1,0,+1} * scale theo kenh dau ra (STE)
    policy_head_channels: int = 2       # so kenh conv 1x1 cua policy head
    policy_hidden: int = 0              # >0 = them MLP an (phc*64 -> hidden -> 4672); 0 = kieu cu
    value_head_channels: int = 1        # so kenh conv 1x1 cua value head
    value_hidden: int = 0              # >0 = Linear(vhc*64 -> hidden -> 1); 0 = kieu cu
    fast_inference: bool = True         # BN-fold + TorchScript trace cho predict_batch
                                        # (MCTS/self-play nhanh ~25-35%; toán tương đương,
                                        #  nếu trace lỗi tự fallback eager)

    # ---- MCTS ------------------------------------------------------------
    num_simulations: int = 10       # số lượt simulate cho mỗi nước trong self-play
    cpuct: int = 2                  # hệ số exploration trong PUCT
    temp_initial: float = 1.0       # temperature khi chọn nước (đầu game)
    temp_moves: int = 10            # số nước đầu dùng temp_initial
    temp_final: float = 0.2         # temperature sau temp_moves (0 = greedy thuần,
                                    # 0.2~0.3 = vẫn gần greedy nhưng phá vòng lặp)
    detect_repetition: bool = True  # kết thúc ván khi lặp đủ lần (FIDE)
    repetition_count: int = 3       # 3 = FIDE; 5 = luật tự động hoà mở rộng
    avoid_repetition: bool = True   # lọc nước dẫn tới vị trí đã thấy (phá vòng lặp)
    mcts_avoid_repetition: bool = True  # coi nước lặp trong cây MCTS là hoà (0.0)
    mcts_mate_distance: bool = True     # ưu tiên mate gần (mate-in-1 > mate-in-3) + điểm mate > mọi giá trị mạng
    material_guard: bool = True        # bật "tư duy giữ quân": chỉnh prior gốc theo SEE
                                        # (phạt nước treo quân; pos_scale=0 -> không thưởng)
    material_guard_beta: float = 2.0    # độ mạnh phạt nước treo quân (pawn units)
    material_guard_pos_scale: float = 0.0  # he so phan safety > 0 (0=chi phat nuoc treo
                                           # quan, khong thuong nuoc an quan)
    material_quiescence: bool = False   # quiescence vat chat o moi leaf MCTS: cong/tru
                                        # gia tri quan an duoc bang SEE (khong can mang doan)
    material_quiescence_scale: float = 0.7  # do manh (1 pawn ~ +0.25 logit value)
    material_quiescence_depth: int = 4  # do sau SEE cho best capture o leaf
    mcts_endgame_shaping: bool = False  # (thu nghiem, mac dinh TAT) thuong ep vua ra bien
                                        # + keo vua gan: bench KQK/KQK2/KRK 64 sims
                                        # 6/9 mate vs 7/9 khi tat -> khong giup, tat
    dirichlet_alpha: float = 0.3    # noise ở root (khuyến khích khám phá)
    dirichlet_epsilon: float = 0.25
    mcts_batch: int = 32            # số node đánh giá chung 1 lượt forward NN
                                    # (benchmark sạch 128 sims trên i5-8250U:
                                    #  batch 16 = 169 ms, 32 = 145 ms, 48 = 141 ms;
                                    #  64 sims batch32 = 74 ms; 32 sims = 40 ms.
                                    #  Virtual loss lan truyền cả đường đi + dừng
                                    #  batch khi hết frontier -> batch lớn không
                                    #  còn kẹt vòng chọn lại như trước)

    # ---- Self-play & huấn luyện -----------------------------------------
    games_per_iteration: int = 2    # số ván tự chơi mỗi vòng lặp
    epochs_per_iteration: int = 1   # số epoch train trên buffer mỗi vòng
    batch_size: int = 64
    replay_buffer_size: int = 20000
    lr: float = 0.001               # learning rate khởi đầu
    lr_decay_rate: float = 0.6      # lr *= rate mỗi lr_decay_steps iteration
    lr_decay_steps: int = 100
    weight_decay: float = 1e-4

    # ---- Đối chiếu / gating (so sánh model mới với model cũ) -------------
    use_gating: bool = False        # True = chỉ chấp nhận model mới nếu thắng model cũ
    eval_games: int = 4             # số ván đấu khi so sánh
    eval_simulations: int = 10

    # ---- Checkpoint ------------------------------------------------------
    checkpoint_dir: str = "checkpoints"
    resume_from: str = ""           # đường dẫn checkpoint để tiếp tục ("" = không)
    save_every: int = 1             # lưu checkpoint mỗi N iteration
    save_buffer: bool = False       # có lưu replay buffer vào checkpoint không
                                    # (tắt để checkpoint nhỏ; bật để resume chính xác)
    fresh_buffer: bool = False      # khi resume: bỏ replay buffer cũ trong checkpoint,
                                    # chỉ giữ weight (xả dữ liệu nhãn hoà giả từ ván cắt ngang)
    max_snapshots: int = 5          # giữ tối đa N file iter_*.pt gần nhất (tránh đầy đĩa)
    min_free_mb: int = 1024         # bỏ qua best/snapshot nếu đĩa còn ít hơn ngưỡng này (MB)
    smoke_test: bool = False        # chạy 1 ván + 1 bước train rồi thoát
    max_plies: int = 400            # giới hạn nước/ván (tránh ván không bao giờ kết thúc)
    no_progress_plies: int = 40     # không nước bắt/quân trong 40 plies -> hoà
                                    # (rút gọn của luật 50 nước=100 plies, chặn shuffle)
    opening_random_plies: int = 6   # đi ngẫu nhiên N nước đầu mỗi ván self-play
                                    # (tăng đa dạng thế cờ -> nhiều ván phân định)
    discard_truncated: bool = True  # [deprecated] xem `truncated_label` bên dưới;
                                    # giữ lại để load được checkpoint cũ
    truncated_label: str = "material"  # nhãn cho ván chạm max_plies chưa phân định:
                                    # "material" = chấm theo quân lực (mặc định, giữ
                                    #   dữ liệu + tạo nhãn ~0 khi cân bằng -> hết
                                    #   bệnh "lúc nào cũng chấm mình thắng")
                                    # "draw" = gán hoà 0; "discard" = bỏ dữ liệu ván
    value_label_scale: float = 0.9  # làm mềm nhãn value: ±1 -> ±0.9 (tính lúc tính loss,
                                    # áp cho cả buffer cũ). Tanh với nhãn ±1 bị đẩy bão
                                    # hoà -> mạng "lúc nào cũng chấm mình thắng".
    value_loss_weight: float = 1.0  # trọng số value loss trong policy+value (boost dùng 0.25
                                    # để gradient value không kéo lệch feature policy)

    # ---- Thầy Stockfish (imitation learning) ------------------------------
    # "Học phải có thầy": mỗi teacher_every iteration, Stockfish phân tích
    # teacher_positions vị trí lấy từ ván self-play rồi mạng học bắt chước:
    #   - policy target = softmax trên điểm centipawn của teacher_multipv nước tốt nhất
    #   - value target  = tanh(cp / teacher_value_scale) (theo bên đang đi)
    # Vẫn tự chơi + tự học như cũ; thầy chỉ "chấm bài" cho vị trí đã đi.
    teacher_stockfish: str = ""  # đường dẫn exe Stockfish ("" = tắt thầy)
    teacher_every: int = 0       # mỗi N iteration gọi thầy (0 = tắt)
    teacher_positions: int = 64  # số vị trí thầy chấm mỗi lần gọi
    teacher_depth: int = 12      # độ sâu suy nghĩ của thầy (10-16 hợp lý trên CPU yếu)
    teacher_multipv: int = 4     # số nước tốt nhất thầy gợi ý -> policy target
    teacher_tau: float = 50.0    # nhiệt độ softmax (cp) cho policy target của thầy
    teacher_value_scale: float = 400.0  # value = tanh(cp/400): ±100cp≈0.24, ±400≈0.76
    teacher_repeat: int = 1      # nhân bản mỗi ví dụ thầy (ví dụ ×N vào buffer =
                                 # tăng trọng số "học bắt chước", không tốn CPU thầy)
    teacher_pv_moves: int = 10   # thầy chấm CẢ CHUỖI N nước đầu của PV (không chỉ
                                 # nước đầu): vị trí dọc theo đường PV nhận policy
                                 # one-hot đúng y chang nước thầy đi + value đổi
                                 # dấu mỗi nước. 0 = tắt (chỉ nước đầu như cũ)

    # ---- "Suy nghĩ": đầu trả lời + lặp K-pass ----------------------------
    reply_loss_weight: float = 0.1  # trọng số loss reply_head (mask: chỉ vị trí
                                    # teacher PV có label nước trả lời)
                                    # 0.3 -> 0.1: gradient qua chung trunk day
                                    # duoc (bat dau tu 0.3 bi hoc top-1 42->31)
    reply_detach: bool = True       # True: reply_head doc hoi tu trunk DA DETACH
                                    # (trunk khong bi day boi gradient reply —
                                    # an toan, head van hoc duoc readout).
                                    # --no-reply-detach: cho gradient vao trunk
                                    # (stage sau, can theo doi top-1 that ky)
    think_steps: int = 2            # K-pass: blocks (trọng số chung) áp K lần
                                    # khi "nghĩ lặp". K=1 ≡ não cũ (parity giữ)
    think_prob: float = 0.0         # xác suất mỗi batch train chạy think_steps
                                    # 0.2 -> 0.0: tat K-pass truoc (stage 1) —
                                    # 2 iter voi think=2x0.2 bi top-1 42->31;
                                    # bat lai tu tu (--think-prob 0.1) sau khi
                                    # on dinh. Con lai think=1 -> K=1 dominate

    # ---- Hệ thống --------------------------------------------------------
    device: str = "cpu"
    num_threads: int = 4
    seed: int = 42
    max_iterations: int = -1        # -1 = chạy vô hạn đến khi người dùng dừng
    log_file: str = "train.log"

    @classmethod
    def from_args(cls) -> "Config":
        """Parse command line, ghi đè lên giá trị mặc định."""
        defaults = cls()
        parser = argparse.ArgumentParser(
            description="AlphaZero-style self-learning chess engine (CPU)."
        )
        for f in fields(cls):
            default = getattr(defaults, f.name)
            flag = "--" + f.name.replace("_", "-")
            if isinstance(default, bool):
                parser.add_argument(flag, action="store_true",
                                    default=default, help=f"(mặc định: {default})")
                parser.add_argument("--no-" + f.name.replace("_", "-"),
                                    action="store_false", dest=f.name,
                                    help=f"tắt {f.name}")
            else:
                parser.add_argument(flag, type=type(default),
                                    default=default, help=f"(mặc định: {default})")
        args = parser.parse_args()
        return cls(**vars(args))

    def to_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(**json.load(fh))
