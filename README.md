# AlphaZero Chess — Engine tự học cờ vua (học giám sát → quân lực → tự chơi + thầy)

Engine cờ vua phát triển theo **3 giai đoạn**, đều chạy được trên CPU laptop:

1. **Học giám sát** từ ván cờ thật (PGN/JSONL) — mạng học "nước người hay đi".
2. **Học giá trị quân** — value head được dạy trực tiếp giá trị từng quân cờ
   (thiếu hậu phải đau, mất xe phải tiếc) bằng vị trí tổng hợp.
3. **Học tăng cường** — self-play + MCTS, có **thầy Stockfish** chấm bài
   (imitation learning), mạng tự cải thiện vô hạn.

> `python-chess` chỉ đóng vai trò *bộ luật* (sinh nước hợp lệ, xác định
> thắng/thua), không phải nguồn tri thức cờ vua. Tri thức đến từ dữ liệu ván
> thật (giai đoạn 1–2) và từ tự chơi + thầy (giai đoạn 3).

**Trạng thái (29/12/2026):** model **chưng cất từ Stockfish** (100k vị trí,
depth 8, multi-PV 4, 64 kênh × 5 block, 1.591.499 tham số): top-3 **51,5%** /
top-1 29,2% / top-5 63,1% khớp nước tốt nhất của Stockfish trên 5k vị trí giữ
lại, value đúng dấu 83,5%, MAE 0,297 (base 0,581). Đấu thử: thắng bot quân lực
**8–0**, thắng Stockfish skill 0 depth 1 **5–2–1** ở 256 sims (69%; bản cũ chỉ
25%) và 1–2–1 trước depth 2. `brain.html`, ONNX Android và `brain_latest.npz`
đã xuất + parity (value lệch <0,001, top-3 trùng). Chi tiết ở mục 17.

---

## 1. Kiến trúc tổng thể

```
        ┌──────────────── GIAI ĐOẠN 1–2: học có giám sát ────────────────┐
        │  JSONL (fen, nước đi, kết quả) + vị trí quân lực tổng hợp      │
        │        │                                                        │
        │        ▼                                                        │
        │  train_dataset.py ──► L = CE(π, p) + (label − v)²              │
        └────────────────────────────┬─────────────────────────────────────┘
                                     │ checkpoints/supervised.pt
                                     ▼
        ┌──────────────── GIAI ĐOẠN 3: học tăng cường ──────────────────┐
        │                    ┌──────────────┐                            │
        │                    │  Bàn cờ mới  │                            │
        │                    └──────┬───────┘                            │
        │       ┌──────────────────▼──────────────────┐                  │
        │       │  MCTS (mỗi nước, N simulations)     │◄─────┐          │
        │       │  - selection theo PUCT              │      │          │
        │       │  - expansion bằng mạng neural       │      │          │
        │       │  - backup giá trị (đảo dấu)         │      │          │
        │       └──────────────────┬──────────────────┘      │          │
        │                  phân phối visit counts            │          │
        │       ┌──────────────────▼──────────────────┐      │          │
        │       │ Chọn nước (temperature)             │      │          │
        │       └──────────────────┬──────────────────┘      │          │
        │                  kết thúc ván? ── chưa ────────────┘          │
        │                       │ xong                                  │
        │       ┌───────────────▼────────────────────┐                  │
        │       │  Replay buffer (kết quả ván z)     │                  │
        │       │  + Thầy Stockfish chấm (π*, v*)    │◄── teacher.py    │
        │       └───────────────┬────────────────────┘                  │
        │                       ▼                                       │
        │       ┌────────────────────────────────────┐                  │
        │       │ Train: L = CE(π, p) + (s·z − v)²   │                  │
        │       └───────────────┬────────────────────┘                  │
        │                       ▼                                       │
        │       checkpoints/latest.pt ──► lặp lại                       │
        └───────────────────────────────────────────────────────────────┘
```

### Các file

| File | Vai trò |
|------|---------|
| `config.py` | Mọi hyperparameter, parse CLI, lưu/đọc config JSON |
| `chess_game.py` | Biểu diễn bàn cờ → planes; mã hoá/giải mã nước (4672); `material_z()` |
| `network.py` | Residual CNN + 2 head: policy (4672 logits), value (scalar) |
| `mcts.py` | Cây MCTS, PUCT, expansion, backup, Dirichlet noise |
| `algo_search.py` | Thuật toán alpha-beta + quiescence + đánh giá tĩnh centipawn (lớp tìm kiếm tường minh) |
| `refine_reasoner.py` | **Tự sửa**: policy sinh bản nháp → phê bình (alpha-beta + SEE) → sửa dần qua các vòng sâu hơn |
| `self_play.py` | Sinh một ván tự chơi, tạo training examples |
| `trainer.py` | Replay buffer, training step, save/load checkpoint |
| `train.py` | Vòng lặp học tăng cường: self-play → (thầy) → train → checkpoint |
| `train_dataset.py` | **Học giám sát** từ JSONL + vị trí quân lực tổng hợp (giai đoạn 1–2) |
| `gen_sf_labels.py` | Sinh nhãn **chưng cất Stockfish** multi-PV (top nước + xác suất mềm + value) |
| `distill_sf.py` | Huấn luyện mạng từ nhãn Stockfish (soft-CE + hard-CE + MSE) |
| `teacher.py` | **Thầy Stockfish**: chấm vị trí self-policy → nhãn π*, v* |
| `diag_material.py` | **Chẩn đoán**: value head có biết giá trị quân? policy có biết ăn quân treo? |
| `measure_value.py` | Chẩn đoán value head có bão hoà hay không |
| `export_html.py` | Gói checkpoint → `brain.html` (chơi bằng trình duyệt, không cần PyTorch) |
| `evaluate.py` | Đấu giữa 2 model (dùng cho gating) |
| `play.py` | Con người đấu với model đã học qua terminal |
| `watch.py` | Xem self-play chạy |
| `test_encoding.py` | Kiểm tra round-trip mã hoá nước |
| `test_rules.py` | Kiểm tra luật cờ (FIDE) |

---

## 2. Biểu diễn bàn cờ (input)

Mỗi vị trí được mã thành **14 kênh 8×8**, luôn theo góc nhìn của bên đang đi
(để mạng không cần học thêm "ai đang đi"):

- 6 kênh: quân mình (pawn, knight, bishop, rook, queen, king)
- 6 kênh: quân đối phương
- 1 kênh: vị trí đã lặp lại hay chưa (`use_repetition_plane`, mặc định tắt vì tốn CPU)
- 1 kênh: halfmove clock / 100 (thông tin tiến triển của ván)

Nếu bật `extended_state=True` (mặc định trong checkpoint hiện tại) thêm 6 kênh:
side-to-move, 4 kênh quyền nhập thành, ô en passant → **20 kênh** (20 planes).

Nếu `history = H`, input là **20·H** kênh gồm H vị trí gần nhất. Mặc định
`H = 1` để chạy nhanh trên CPU; tăng lên 2–4 nếu máy đủ khoẻ.

## 3. Mã hoá nước đi (policy = 4672)

Dùng encoding 8×8×73 của AlphaZero:

- 56 plane: nước kiểu hậu (8 hướng × 7 khoảng cách)
- 8 plane: nước mã
- 9 plane: phong cấp dưới (3 hướng × rook/bishop/knight)

Phong cấp thành hậu được mã như nước hậu thường đến hàng cuối (không cần plane
riêng). Nhờ đó mọi nước hợp lệ ánh xạ **duy nhất** tới một chỉ số `0..4671`.
Trước softmax, mọi chỉ số không hợp lệ bị chặn bằng `-∞` (legal move mask),
nên mạng không bao giờ chọn nước sai luật.

`test_encoding.py` đã kiểm tra round-trip trên nhiều vị trí (phong cấp, nhập
thành, kiwipete, 50 vị trí ngẫu nhiên).

## 4. Mạng neural

```
input (20·H, 8, 8)
   │
 conv 3×3 → BN → ReLU  (C filter)
   │
 [ResidualBlock × B]    (conv-BN-ReLU-conv-BN + skip)
   │
   ├── policy head: conv1×1 → 2 kênh → flatten → Linear → 4672 logits
   └── value head:  conv1×1 → 1 kênh → flatten → Linear → ReLU → Linear → tanh
```

Checkpoint hiện tại: `C=64, B=5` → **988.679 tham số** (gộp BatchNorm).

## 5. MCTS + PUCT

Với node `s`, mỗi nước `a` dẫn tới node con `s'`:

```
U(s,a)  = c_puct · P(s,a) · sqrt(N(s)) / (1 + N(s'))
score   = -Q(s') + U(s,a)
Q(s')   = W(s') / N(s')
```

- `P(s,a)` là prior từ mạng, `N` số lượt thăm, `W` tổng giá trị.
- Dấu `-` vì `Q(s')` là giá trị của **đối phương**; từ góc nhìn node hiện tại
  phải đảo dấu.
- Khi backup, giá trị lại bị đảo dấu sau mỗi cấp (value luôn tính theo góc nhìn
  người đang đi tại node đó).
- Ở root thêm Dirichlet noise: `P' = (1-ε)·P + ε·Dirichlet(α)` để khuyến khích
  khám phá.

Sau N simulations, **policy target** = phân phối số lượt thăm ở root.
Nước được đi thực tế chọn theo `counts^(1/τ)`: `τ = 1` trong `temp_moves`
nước đầu, sau đó `τ ≈ 0.3` (gần như chọn nước thăm nhiều nhất).

---

## 6. Giai đoạn 1 — Học giám sát từ ván thật (`train_dataset.py`)

Từ "mạng không biết gì" (top-1 6,2% = đoán ngẫu nhiên) lên "chơi đúng kiểu
người" — học trực tiếp các nước đi trong dataset:

```powershell
# 1 file JSONL
python train_dataset.py --data data.jsonl --epochs 20 --out checkpoints/supervised.pt

# Nhiều file (gộp lại) + giá trị quân cùng lúc
python train_dataset.py --data cu.jsonl moi.jsonl --checkpoint checkpoints/supervised.pt `
  --epochs 10 --material 8000 --material-repeat 3 --out checkpoints/supervised.pt
```

**Dữ liệu** dạng JSONL mỗi dòng:

```json
{"fen": "rnbqkbnr/...", "move_uci": "e2e4", "turn": "white", "elo": 590, "result": "0-1"}
```

**Đánh giá** sau mỗi lượt train: top-1 / top-3 / top-5 (nước đúng có nằm trong
kết quả mạng không, **chỉ tính trên các nước hợp lệ**), % value đúng dấu,
value MAE.

### Nhãn value "hòa trộn" (quan trọng)

Ván amateur có nhiều kiểu thắng **không phải do hơn quân** (thắng do đối thủ
hết giờ, ván cắt ngang...) — học thẳng `result` sẽ dạy value head "quân lực
không quan trọng". Vì thế nhãn value được hòa trộn:

```
w      = min(0.7, |material_z(board)|)     # thế càng lệch quân thì càng tin quân lực
value  = (1−w)·game_result + w·material_z
```

Thế cân bằng → học từ kết quả ván; thế lệch quân → học theo chênh lệch quân.

### Vị trí quân lực tổng hợp (`--material`)

Tự sinh vị trí bằng cách **gỡ 1–4 quân cờ** khỏi FEN trong dataset (giữ vua
đúng luật, bỏ nhập thành/en passant, yêu cầu vị trí còn hợp lệ):

- `--material N` — thêm N vị trí tổng hợp (nhãn `value = material_z`,
  **policy = 0** → không tạo gradient policy, chỉ dạy value).
- `--material-repeat N` — nhân bản N lần (tăng trọng số).
- `--material-only` — train **chỉ** trên vị trí quân lực (value học thuần,
  không bị nhãn ván nhiễu kéo). Dùng rồi phải chạy pha mixed để hồi policy.
- `--value-head-only` — đóng băng trunk + policy (BN ở eval mode), chỉ train
  `value_head` → học quân lực **không thể** làm hỏng top-1 hay feature.

### Công thức train

```
L = CE(π, p) + (label − v)²        # policy: one-hot nước thật; value: nhãn hòa trộn
```

**Công thức pha đã kiểm chứng** (máy 4 nhân, ~1–3 giờ/mẻ):

| Pha | Lệnh | Kết quả |
|-----|------|---------|
| 1. Giám sát | `--data cu.jsonl moi.jsonl --epochs 15` | top-1 → 70%+ |
| 2. Quân lực | `--material-only --material 8000 --material-repeat 4 --epochs 12` | value fit ±0,9 (nhưng policy vỡ) |
| 3. Hồi policy | `--material 8000 --material-repeat 3 --epochs 8` (mixed) | policy về ~89%, quân lực giữ ~±0,5 |

> **Bài học đã gặp:** mọi pha `--material-only` đều làm policy top-1 sụt
> (17% → cần pha mixed hồi); đổi trunk bằng lr thấp cũng vẫn kéo lệch policy
> head. Luôn luôn kết thúc bằng pha mixed.

---

## 7. Giai đoạn 2 — Value head biết giá trị quân cờ (`diag_material.py`)

```powershell
python diag_material.py --checkpoint checkpoints/supervised.pt
```

Hai bài test:

1. **Value**: đặt bàn cờ thiếu đúng 1 quân (hậu/xe/mã/tốt) cho một bên →
   value phải **đúng dấu và đúng bậc** (thiếu hậu đau nhất, thiếu tốt ít nhất).
2. **Policy**: nước ăn quân **treo** (quân địch không được bảo vệ) phải nằm
   top-1/top-3 trong phân phối.

Kết quả đã đạt (sau chu trình pha A–E):

| Vị trí | Đầu tiên | Sau huấn luyện |
|--------|----------|----------------|
| Thiếu hậu | ±0,01–0,34 (sai chiều) | **−0,72 / +0,66** |
| Thiếu xe | sai chiều | **−0,55 / +0,39** |
| Fit tổng hợp (corr / MAE) | 0,375 / 0,60 | **0,80 / 0,32** |
| Ăn quân treo | rank 30/30 | **rank 1–4** |

`measure_value.py` là chẩn đoán bổ sung: value head có bị **bão hoà**
(`|v|>0,9` ở gần mọi vị trí) hay không — xem mục 15.

---

## 8. Giai đoạn 3 — Học tăng cường + thầy Stockfish

Tự chơi không thì mạng tiến rất chậm (mất hàng nghìn iteration mới biết nhìn
nước ăn quân). `teacher.py` dùng **Stockfish** chấm bài các vị trí self-play,
mạng học bắt chước thầy — vẫn tự chơi, thầy chỉ thêm tín hiệu chất lượng cao
(kiểu Expert Iteration). **Đánh giá của Stockfish bản chất là quân lực** →
thầy cũng củng cố value head tự nhiên.

```powershell
# Khởi động từ checkpoint đã học giám sát, buffer sạch, thầy chấm mỗi iteration
python train.py --resume-from checkpoints/supervised.pt --save-buffer `
  --num-simulations 40 --games-per-iteration 6 --epochs-per-iteration 2 `
  --num-threads 6 --max-plies 200 --opening-random-plies 10 --temp-final 0.3 `
  --teacher-stockfish stockfish/stockfish.exe --teacher-every 1 `
  --teacher-positions 96 --teacher-repeat 2 --teacher-depth 12 --teacher-multipv 4
```

### Cài thầy (1 lần)

```powershell
# Tải bản chính thức từ GitHub release của Stockfish (vd sf_19):
# https://github.com/official-stockfish/Stockfish/releases
# Giải nén file exe vào thư mục stockfish/ (đã nằm trong .gitignore)
```

### Thầy chấm như thế nào

- Lấy ngẫu nhiên `teacher_positions` vị trí trong các ván self-play vừa chơi.
- Stockfish phân tích `depth=12` (tuning bằng `--teacher-depth`), `multipv=4`.
- **Policy target** = softmax trên điểm centipawn (`teacher_tau=50`) của 4 nước
  tốt nhất thầy tìm được → mạng học "nước nào hay theo thầy".
- **Value target** = `tanh(cp / 400)`: ±100cp ≈ 0,24 · ±400cp ≈ 0,76 ·
  chiếu hết ≈ ±1 → đánh giá của thầy, quy về bên đang đi.
- `teacher_repeat=N` — mỗi vị trí được lặp N lần trong batch (tăng trọng số
  mà không tốn thêm thời gian Stockfish).
- Ví dụ được nạp vào **cùng replay buffer**, huấn luyện bằng đúng loss cũ
  (CE + MSE) — không cần thay đổi gì khác.

| Tham số | Ý nghĩa | Mặc định |
|---------|---------|---------|
| `teacher_stockfish` | đường dẫn exe (`""` = tắt) | `""` |
| `teacher_every` | mỗi N iteration gọi thầy | 0 (tắt) |
| `teacher_positions` | vị trí chấm mỗi lần gọi | 64 |
| `teacher_depth` | độ sâu thầy suy nghĩ | 12 |
| `teacher_multipv` | số nước tốt nhất thầy gợi ý | 4 |
| `teacher_tau` | nhiệt độ softmax (cp) cho policy | 50 |
| `teacher_value_scale` | cp chia để ra value (`tanh(cp/scale)`) | 400 |
| `teacher_repeat` | nhân bản ví dụ thầy | 1 |

> **Bài học về buffer:** khi resume từ checkpoint học giám sát, buffer cũ
> (20k ví dụ từ não **yếu trước khi học**) chứa target policy MCTS cũ — train
> lại sẽ học ngược (policy_loss 4,3 → yavaş chậm quên bài đã học). **Luôn
> xóa buffer cũ khi đổi "bộ não"**: copy checkpoint → `ck['buffer'] = []` →
> lưu thành file riêng rồi `--resume-from` file đó.

> Lưu ý: máy yếu thì giảm `teacher_depth` xuống 10–11 hoặc tăng
> `teacher_every` lên 5–10. Thầy tốn CPU cả trong lúc self-play chạy —
> nếu máy chỉ có 4 nhân, giữ `Threads=2` cho Stockfish như mặc định.

---

## 9. Loss (cả 3 giai đoạn dùng chung một mạng)

```
L = CE(π_target, p_logits) + (s·z − v)²
```

- `π_target`: one-hot nước thật (giám sát) / phân phối visit counts MCTS
  (tự chơi) / softmax điểm Stockfish (thầy).
- `z`: kết quả ván (+1 thắng, -1 thua, 0 hoà) hoặc nhãn hòa trộn quân lực
  (giám sát), quy đổi theo bên đã đi nước đó.
- `s = value_label_scale` (mặc định 0.9): **làm mềm nhãn value** khi tính loss.
  Tanh với nhãn ±1 bị đẩy bão hoà → mạng "lúc nào cũng chấm mình thắng";
  nhãn ±0.9 giữ gradient còn chỗ thở.
- `v`: đầu ra value head.
- Optimizer Adam, weight decay, learning rate giảm dần theo số iteration.

---

## 10. Checkpoint & chạy liên tục

Mỗi iteration lưu:

- `checkpoints/latest.pt` — luôn cập nhật (dùng để resume); là file **duy nhất** chứa replay buffer
- `checkpoints/best.pt` — model tốt nhất (nếu bật gating), không chứa buffer cho nhẹ
- `checkpoints/iter_XXXXX.pt` — snapshot theo số iteration, không chứa buffer, chỉ giữ tối đa `max_snapshots` (mặc định 5) file gần nhất
- `checkpoints/config.json` — cấu hình đã dùng

Các file riêng theo giai đoạn:

| File | Nội dung |
|------|----------|
| `checkpoints/supervised.pt` | Não đã học giám sát + quân lực (nguồn cho RL) |
| `checkpoints/rl.pt` | Bản copy supervised với **buffer ròng** (bắt đầu RL sạch) |

> Vì sao phải tách buffer: buffer 20.000 examples nặng ~470 MB/file. Bản đầu
> ghi buffer vào cả 3 file mỗi iteration khiến `checkpoints/` phình lên
> ~46 GB và làm đầy đĩa (`ios_base::badbit`). Nay `best.pt`/snapshot bỏ buffer,
> snapshot cũ tự bị cắt, và lỗi ghi đĩa chỉ bị bỏ qua (log lại) chứ không làm
> sập tiến trình; `latest.pt` vẫn luôn được cố ghi mỗi iteration.

Checkpoint chứa: `model.state_dict`, `optimizer.state_dict`, replay buffer,
số iteration và cấu hình. Ghi qua file `.tmp` rồi `os.replace` → **ghi nguyên tử**,
không hỏng file nếu máy tắt đột ngột.

Nhấn `Ctrl+C` → engine lưu checkpoint cuối rồi thoát graceful.
Chạy tiếp: `python train.py --resume-from checkpoints/latest.pt`.

---

## 11. Hướng dẫn chạy

```powershell
# Cài đặt (đã làm)
python -m pip install torch python-chess numpy

# Kiểm tra pipeline trong 1 ván
python train.py --smoke-test

# Kiểm tra mã hoá nước + luật
python test_encoding.py
python test_rules.py

# ── Giai đoạn 1–2: học giám sát từ data ──
python train_dataset.py --data dataset.jsonl --epochs 20 --out checkpoints/supervised.pt
python diag_material.py --checkpoint checkpoints/supervised.pt

# ── Giai đoạn 3: học tăng cường + thầy ──
python train.py --resume-from checkpoints/rl.pt --save-buffer `
  --teacher-stockfish stockfish/stockfish.exe --teacher-every 1

# Đấu thử với AI
python play.py --checkpoint checkpoints/supervised.pt --simulations 50 --human white

# Xuất bản chơi trên trình duyệt (không cần PyTorch)
python export_html.py --checkpoint checkpoints/supervised.pt
```

Log vừa in ra màn hình vừa ghi vào `train.log`.

---

## 12. Tuning cho máy không GPU

| Tham số | Ý nghĩa | Demo nhanh | Chạy thật |
|---------|--------|-----------|-----------|
| `num_channels` | độ rộng mạng | 32 | 64–128 |
| `num_blocks` | độ sâu residual | 2 | 5–15 |
| `num_simulations` | số simulate / nước | 5–10 | 25–100+ |
| `games_per_iteration` | ván / vòng | 1–2 | 4–20 |
| `epochs_per_iteration` | epoch train / vòng | 1 | 1–4 |
| `batch_size` | batch train | 32–64 | 128–256 |
| `history` | số vị trí quá khứ | 1 | 4–8 |
| `num_threads` | luồng CPU torch | 4 | số core vật lý |
| `max_plies` | giới hạn nước/ván (tránh lặp vô hạn) | 200 | 400+ |
| `no_progress_plies` | không bắt quân/nước tốt trong N plies → hoà | 60 | 60–100 |
| `temp_final` | temperature sau `temp_moves` (0 = greedy; 0.2 phá vòng lặp) | 0.2 | 0.0–0.2 |
| `avoid_repetition` | lọc nước dẫn tới vị trí đã thấy | True | True |
| `detect_repetition` | kết thúc ván khi lặp theo FIDE | True | True |
| `repetition_count` | số lần lặp để hoà (3 = FIDE, 5 = mở rộng) | 3 | 3–5 |
| `opening_random_plies` | đi ngẫu nhiên N nước đầu ván self-play (đa dạng thế cờ) | 6 | 4–10 |
| `truncated_label` | nhãn cho ván chạm `max_plies` chưa phân định: `material` = chấm theo quân lực (giữ dữ liệu, nhãn cân bằng ~0), `draw` = gán hoà 0, `discard` = bỏ dữ liệu ván | material | material |
| `extended_state` | thêm kênh side-to-move, nhập thành, en passant | False | **True** (checkpoint hiện tại) |
| `fresh_buffer` | khi resume bỏ buffer cũ, chỉ giữ weight | False | False (xem bài học buffer ở mục 8) |

Mẹo:
- Để máy chạy hết công suất, tăng `num_threads` tới số core vật lý.
- Muốn hội tụ nhanh hơn: giảm `num_simulations` nhưng tăng `games_per_iteration`
  → nhiều dữ liệu hơn, mỗi nước kém sâu đi một chút.
- `temp_moves` lớn → nhiều nước ngẫ nhiên đầu ván → đa dạng dữ liệu nhưng
  ván dài. Giảm xuống 8–15 để ván ngắn hơn.

## 13. Kỳ vọng thực tế

- **Học giám sát** cho kết quả thấy ngay: top-1 trên dataset từ ~6% lên
  70–92% tùy độ sạch của data (data Elo thấp nhiều nước sai → trần ~70%).
- **Học tăng cường** tiến chậm trên CPU: mỗi iteration ~10–17 phút (6 ván +
  thầy + train), cần hàng trăm đến hàng nghìn iteration. Nhận biết tiến bộ:
  `policy_loss` giảm dần, ván kết thúc bằng `CHECKMATE` thay vì `MAX_PLIES`.
- Vượt Stockfish thì **không khả thi** trên laptop 4 nhân (Stockfish dùng
  hàng nghìn giờ CPU + kinh nghiệm cờ được code tay 30 năm). Mục tiêu hợp lý:
  chơi chắc, biết nhìn nước ăn/chiếu, không lỗi ngớ ngẩn.
- Nếu có GPU sau này, chỉ cần đổi `device` và tăng `num_channels/num_blocks`;
  phần còn lại giữ nguyên.

## 14. Đọc log & xử lý ván bị lặp

Log mỗi iteration có dạng:

```
ván 1/6: {'plies': 162, 'result': 0, 'reason': 'DRAW'} | examples=162 | buffer=558
teacher: {'cham': 96, 'of': 96, 'depth': 12, 'multipv': 4, 'xN': 2}
train: {'policy_loss': 2.50, 'value_loss': 0.21, 'total_loss': 2.71, 'steps': 106}
```

- `policy_loss` giảm dần theo thời gian → mạng đang học được phân phối của MCTS.
  Mức ~2 là **bình thường** với target MCTS (phân bố trải trên ~30 nước);
  one-hot ~0,3 chỉ có khi học thẳng dataset (giám sát).
- `value_loss` nhỏ và dao động → đánh giá kết quả ván đang dần chuẩn.
- `reason`: `CHECKMATE` / `REPETITION` (lặp 3 lần theo FIDE) /
  `NO_PROGRESS` (60 plies không bắt quân/nước tốt) / `MAX_PLIES` / `DRAW`.

**Xử lý vòng lặp lặp nước:**

- `avoid_repetition = True` (mặc định): khi chọn nước đi thực tế, engine ưu tiên
  các nước dẫn tới **vị trí chưa từng xuất hiện** trong ván, nhưng vẫn lấy theo
  xác suất của MCTS. Ván vì thế tiếp tục tới chiếu hết / luật 50 nước / `max_plies`.
- `detect_repetition = True` + `repetition_count = 3`: hoà đúng luật FIDE khi
  vị trí lặp 3 lần. Điều này **chỉ an toàn vì có `avoid_repetition`**: bộ lọc
  đã chặn hầu hết vòng lặp trước khi chúng đạt 3 lần. Nếu tắt `avoid_repetition`
  mà vẫn bật lặp 3 lần, mọi example sẽ nhận `z = 0`, `value_loss` về ~0 và
  mạng học sai "mọi vị trí đều hoà". Đừng làm vậy.
- Nếu vẫn hay `MAX_PLIES`, tăng `--num-simulations` (vd 20–40) và
  `--games-per-iteration`. Mạng càng nhìn xa thì ván càng có kết quả phân định.
- Muốn greedy thuần: `--temp-final 0.0` (vẫn có `avoid_repetition` chặn lặp).
- **Dấu hiệu plateau (~iteration 100)**: `policy_loss` đứng ở ~1.86, phần lớn
  ván chạm `max_plies` với `reason: MAX_PLIES`, `value_loss` về ~0.005. Nguyên
  nhân: ván bị cắt ngang bị gán nhãn hoà (`z=0`) nên value head học "gần như
  mọi thế đều hoà", còn cả hai ván mỗi iteration đều từ thế khởi điểm giống
  nhau. **Bệnh lịch sử**: khi `discard_truncated=True` (hành vi `truncated_label="discard"`),
  ván cắt bị bỏ khiến ~82% dữ liệu mất đi và value head chỉ học nhãn ±1 →
  cực trị hoá ("lúc nào cũng chấm mình thắng"). Mặc định nay là
  `truncated_label="material"`: ván hết nước mà quân lực cân bằng nhận nhãn
  ~0 (hoà thật), hơn thua rõ nhận ±(0..1) — dữ liệu được giữ và phân phối
  nhãn có cả 0 lẫn ±1. Kèm theo đó `value_label_scale=0.9` làm mềm nhãn khi
  tính loss (mục 9), và `opening_random_plies` tạo đa dạng thế cờ.
- **`avoid_repetition` có 3 lớp**: (1) cấm quay lại vị trí đã thấy (`_transposition_key`),
  (2) cấm hoàn tác nước mình ngay trước, (3) cấm đi lại cùng cặp ô `from→to`
  lần thứ 3 trở đi, và cấm quay lại cùng một *bố trí quân* (`board_fen`).
  Lớp (3) là thứ cuối cùng dập được kiểu `Bb2↔Bc1` kéo dài 60 nước.
- **Nếu ván vẫn kéo tới `max_plies`**: đó là hành vi "kéo dài để lấy hoà thay vì
  thua" (hoà = 0 > thua = -1). `no_progress_plies` là hàng rào chặn shuffle:
  quá 60 plies không bắt quân/không đi tốt thì hoà. Giảm xuống `40` nếu muốn
  dứt khoát hơn, tăng `100` nếu muốn đúng luật FIDE 50 nước.

## 15. Chẩn đoán value head (`measure_value.py`)

Vấn đề đã gặp: value head **bão hoà** — chấm ~±1 ở gần như mọi vị trí,
thế khởi điểm cũng bị chấm gần như chắc thắng (+0,99 rồi −0,96 ở hai
iteration khác nhau), khiến MCTS dẫn nước sai vì tin tưởng giả.

```powershell
python measure_value.py
python measure_value.py --checkpoint checkpoints/iter_00150.pt
```

Báo cáo trên 3 loại dữ liệu (thế khởi điểm, ván do chính mạng tự chơi,
ván đi ngẫu nhiên — OOD): giá trị trung bình, tỉ lệ bão hoà `|v|>0,9`,
tỉ lệ thế cân bằng `|v|<0,2`, và tách theo bên đang đi.

Chẩn đoán được dùng để đánh giá sửa chữa:

- **`value_label_scale = 0.9`** (xem mục 9): làm mềm nhãn ±1 → ±0.9 ngay
  lúc tính loss, chặn tanh bão hoà. Áp đồng nhất cho buffer cũ lẫn mới
  nên không cần `--fresh-buffer` khi nâng cấp.
- **`truncated_label = "material"`** (mục 14): thống kê log cho thấy 82%
  ván self-play chạm `max_plies` bị *bỏ* (0 ván kết thúc bằng lặp/pat/hoà
  tự nhiên) → value head chỉ thấy nhãn ±1, không bao giờ thấy nhãn 0.
  Nay ván cắt được chấm theo quân lực: cân bằng → 0, hơn thua rõ → ±.
- Mục tiêu hợp lý: thế khởi điểm gần 0 (cờ mới bắt đầu thì không bên
  nào hơn), tỉ lệ `|v|>0,9` giảm rõ, vẫn giữ được tín hiệu thắng/thua
  (không phải kéo mọi thứ về 0).

## 16. Gói bộ não AI thành 1 file HTML (`export_html.py`)

```powershell
python export_html.py --checkpoint checkpoints/supervised.pt
```

Sinh ra `brain.html` (~2,5 MB) chứa toàn bộ trọng số của checkpoint
(gộp BatchNorm + lượng tử **int16**) cùng bộ luật cờ, MCTS (kèm **tư duy giữ quân** SEE ở root) và giao diện
đấu cờ tự chứa. Mở file bằng trình duyệt là đấu ngay với AI, không cần PyTorch
hay mạng. (Mặc định không truyền `--checkpoint` thì lấy `best.pt`.)

**Kiểm tra parity HTML ↔ PyTorch** sau mỗi lần xuất (bắt buộc trước khi push):

```powershell
# Trên trình duyệt (console) — trả {value, top[{uci,logit}], legalCount}
window.__brainTest("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
```

So với output PyTorch cùng FEN: value lệch ≤0,001, top-3 giống hệt là đạt.

Sau khi xuất: `git add brain.html` → commit → push để bản trên GitHub
cũng được cập nhật.

---

## 17. Kết quả & trạng thái hiện tại

### Học giám sát trên dataset (bảng tổng hợp)

| Chỉ số | Từ đầu | Sau huấn luyện |
|--------|--------|----------------|
| top-1 (Tribui27 36k vị trí) | 6,2% | **92,0%** (20 epoch) |
| top-1 (data gộp 301k vị trí, eval 8k) | 34,6% | **52,7%** (boost masked-CE, 4 epoch) |
| top-3 (data gộp) | 51,2% | **76,0%** |
| top-5 (data gộp) | — | **84,4%** |
| Value đúng dấu / MAE | 35,8% / 0,60 | **81,1% / 0,430** |
| Fit quân lực (corr / MAE) | 0,375 / 0,60 | **0,80 / 0,32** |

Lưu ý: các số 52,7% / 76,0% / 81,1% ở bảng trên đo trên **data ván người yếu**
(peer Elo ~645) nên không so sánh trực tiếp với số dưới đây. Chính vì học từ
nước đi người yếu mà model cũ chỉ hoà/thua bot quân lực và thua Stockfish
skill 0 depth 1 (0,25 ở 256 sims) — xem mục chưng cất Stockfish.

### Chưng cất Stockfish (29/12/2026)

- **Nguyên nhân model cũ yếu:** policy học theo nước đi của đối thủ ~645 Elo,
  value head yếu; khi đấu MCTS 256 sims chỉ thắng 1/4 ván Stockfish skill 0
  depth 1 (0,25).
- **Dữ liệu:** 100.000 vị trí dedup (25k tribui27 + 40k peer + 35k
  gm_endgames), lọc hợp lệ/chưa kết thúc, gán nhãn Stockfish 19 depth 8,
  multi-PV 4 (`gen_sf_labels.py`): xác suất mềm softmax(cp/50), value
  tanh(cp/400), mate ±1. Tốc độ ~42 vị trí/giây (4 luồng), 0 bỏ qua.
- **Huấn luyện** (`distill_sf.py`): khởi tạo từ `checkpoints/top3_best.pt`
  (64 kênh × 5 block, 20 plane, 1.591.499 tham số); loss = soft-CE 0,7 +
  hard-CE (top-1) 0,3 + MSE value 1,0; 15 epoch, batch 256, AdamW lr 3e-4
  cosine → 1e-5, 4 luồng, chia 95k train / 5k eval. Best chọn theo
  `(top-3, top-1, −MAE)` (epoch 3): **top-1 29,2% / top-3 51,5% / top-5
  63,1% / value đúng dấu 83,5% / MAE 0,297**; epoch cuối MAE 0,275 nhưng
  thua best 0–2 (2 max) khi đối đầu trực tiếp 256 sims nên giữ best.
- **Sức mạnh (MCTS 256 sims, batch 16, tối đa 200 ply):**

| Đối thủ | Bản cũ `top3_best` | Bản chưng cất `sf_distill_best` |
|---------|---------------------|----------------------------------|
| Bot quân lực + nhiễu (8 ván) | 0,50 (2 ván @32 sims) | **1,00 (8W 0D 0L)** |
| Stockfish skill 0 depth 1 (8 ván) | 0,25 (1W 0D 3L) | **0,69 (5W 0D 2L 1max)** |
| Stockfish skill 0 depth 2 (4 ván) | — | 0,38 (1W 1D 2L) |

- **Parity:** ONNX B1/B8 vs PyTorch max |Δvalue| ≤ 1,1e-6, max |Δlogit| ≤
  4,6e-5 (JVM test trên desktop + eval khớp). `brain.html` vs PyTorch trên 3
  FEN chuẩn: value lệch 0,0002–0,0003 (< 0,001), top-3 trùng cả thứ tự.
- `brain.html`, `android/.../model*.onnx`, `exports/brain_latest.npz` và
  `exports/brain_latest.pt` đều đã cập nhật từ `checkpoints/sf_distill_best.pt`
  (iteration 1116).

### Tư duy giữ quân — suy luận vật chất bằng SEE (30/12/2026)

Thay vì chỉ để mạng neural "học thế cờ" rồi đoán value, engine có module
suy luận tường minh về việc giữ quân (`material_reason.py` + tích hợp MCTS):

- `see_fast(board, move)`: Static Exchange Evaluation (chuỗi ăn–đổi–net),
  dùng `attackers_mask` + swap-list, ~0,07 ms/nước ăn.
- `move_safety(board, move)`: vật chất ăn được ngay − mức lợi tối đa đối
  phương ăn lại (SEE) sau nước đi. Nước treo hậu ≈ −9, treo xe ≈ −5, rút quân
  an toàn ≥ 0.
- `material_guard` (bật mặc định: `beta=2.0`, `pos_scale=0.0`): ở root MCTS
  cộng `beta * clip(move_safety, -12, 6)` vào logit trước softmax → giảm
  prior các nước treo quân, **không thưởng** nước ăn quân (chỉ phạt) để
  không làm lệch thế cờ. Đã port sang Android Java (`Chess.moveSafety` +
  `Mcts.addChildren`) và `brain_template.html` (`moveSafetyJs`).
- `material_quiescence` (tắt mặc định): cộng SEE capture gain ở leaf; thử
  nghiệm không giảm blunder nên không bật.

Kết quả benchmark (MCTS 256 sims, batch 16):

| Thí nghiệm | Baseline | material_guard (beta 2.0) |
|---|---|---|
| 60 thế cờ nguy hiểm vật chất: chọn nước treo quân (safety ≤ −1) | 27/60 (45,0%) | **4/60 (6,7%)** |
| Chọn nước có safety tốt nhất | 32/60 (53,3%) | **52/60 (86,7%)** |
| Mất safety trung bình | 1,45 pawn | **0,12 pawn** |
| Đối đầu cùng model, guard ON vs OFF (16 ván, 256 sims) | — | **0,81 (12W 2D 2L)** |
| vs Stockfish skill 0 depth 2 (16 ván, 256 sims) | 0,59 (9W 0D 6L 1max) | 0,53 (8W 0D 7L 1max) |

- Đối đầu Stockfish depth 2: guard và baseline chênh đúng 1 ván trên 16 (trong
  nhiễu); trong khi đối đầu trực tiếp cùng model guard thắng rõ (12W 2D 2L) và
  giảm blunder vật chất từ 45% xuống 6,7% — tức "tư duy giữ quân" không đánh
  đổi sức mạnh thế cờ để giữ quân.

- Kiểm chứng logic: `test_material.py` (SEE, safety, prior shaping, MCTS
  guard/quiescence); Java khớp Python 757/757 nước, JS khớp Python 803/803
  nước trên các thế cờ nguy hiểm; parity `brain.html` vs PyTorch 25/25 FEN
  top-3 trùng, max |Δvalue| = 0,000465 (< 0,001). Android 1.4 / versionCode 5.

### "Mô hình hoạt động như thuật toán" — alpha-beta + quiescence (30/12/2026)

Bên cạnh MCTS/neural, engine có lớp suy luận tường minh kiểu thuật toán cổ điển
(`algo_search.py`, `AlgoSearch.java`, và bản JS trong `brain_template.html`):

- **Tìm kiếm:** negamax alpha-beta với iterative deepening, **quiescence search**
  (nước ăn/phong cấp + thoát chiếu), sắp nước MVV-LVA / killer / history.
- **Đánh giá tĩnh (centipawn):** vật chất + piece-square tables; vua mid/endgame
  theo phase; tượng cặp; tốt thông/cô lập/chồng; xe mở cột.
- **Vai trò model neural:** policy logits chỉ dùng để **xếp thứ tự nước ở root**
  (một forward), còn nước đi do alpha-beta quyết định — hoạt động như một thuật
  toán, không phụ thuộc value head. Policy/MCTS vẫn giữ để chọn khi cần.
- **Chế độ:** Android `Thuật toán` (sâu 3) / `Thuật toán sâu` (sâu 4); `brain.html`
  có `Thuật toán alpha-beta sâu 3` (mặc định) và `sâu 4`. Android local +
  Chess.com mặc định `Thuật toán`.
- **Kết quả bench** (`bench_algo.py`, depth 3, qdepth 4, 8 ván riêng): thắng
  Stockfish skill 0 depth 2 **8W 0D 0L** (1,00), 95 giây; trước đó bản neural
  MCTS 256 + material guard đạt 0,53 (8W 0D 7L 1max / 16 ván). Hai bench khác
  mẫu nên chỉ tham khảo, nhưng cho thấy lớp alpha-beta rất hiệu quả với thế cờ
  có chiến thuật rõ.
- **Kiểm chứng:** `test_algo.py` (mate-in-1, ăn hậu treo, vật chất, không sửa
  board của caller); eval Python/Java/JS khớp **23/23 FEN**, điểm search khớp
  **23/23 FEN** ở depth 1–3 (khác biệt nước đi chỉ ở thế cờ hoà điểm do thứ tự
  nước; root có policy neural nên không gặp trên app). Toàn bộ Java compile OK.

### Tự sửa: nháp → phê bình → sửa dần (31/12/2026)

Lấy cảm hứng từ mô hình sinh văn bản chưa phán xét rồi tự sửa: `refine_reasoner.py`
(bản JS trong `brain_template.html`, bản Java `AlgoSearch.refine`) chạy một vòng lặp
có thể quan sát được:

1. **Bản nháp 0 (chưa phán xét):** policy neural chọn nước có logit cao nhất (một
   forward), không kiểm tra đúng/sai.
2. **Phê bình:** với từng ứng viên, alpha-beta + quiescence chấm điểm sâu dần
   (2 → 3 → 4) và `move_safety` (SEE) bắt lỗi treo quân; xếp hạng = điểm cp −
   15 × số pawn safety âm.
3. **Sửa:** vòng sau chỉ giữ top-5 ứng viên + bản nháp + top-3 policy, chấm lại ở
   depth sâu hơn; hoà mọi tiêu chí thì giữ bản nháp policy. Kết quả trả về nước
   cuối, điểm, số nút và **trace từng vòng** (dòng suy luận trong UI).

- **Chế độ:** Android `Tự sửa` (sâu 3) / `Tự sửa sâu` (sâu 4); `brain.html` có
  `Tự sửa: nháp → phê bình → sửa (sâu 3)` và `Tự sửa sâu 4`. Mặc định vẫn là
  Thuật toán alpha-beta sâu 3 để giữ tốc độ.
- **Kiểm chứng:** `test_refine.py` (bắt lỗi treo tượng do policy đề xuất, giữ mate,
  tie-break bản nháp, không sửa board gốc); JS/Java/Python khớp nước/draft/điểm/
  top-3/trace trên 5 thế cờ mẫu. Trên 120 thế cờ khó (policy top đang treo quân):
  **120/120** bản nháp bị bắt lỗi; sau tự sửa còn **9/120** nước cuối còn safety
  âm (giảm từ 100% xuống 7,5%), **116/120** cải thiện safety, **105/120** đạt
  safety tối đa của thế cờ; trung bình 0,67–0,75 giây/thế cờ (depth 3, Python).
- **Không cần train lại:** model vẫn là `sf_distill_best.pt` (iteration 1116);
  vòng tự sửa là lớp suy luận tất định bọc quanh policy/value, không sửa trọng số.

### Value head biết giá trị quân (diag_material)

| Thế cờ | Trước | Sau |
|--------|-------|-----|
| Trắng thiếu hậu | sai chiều | **−0,72** |
| Đen thiếu hậu | sai chiều | **+0,66** |
| Trắng thiếu xe | sai chiều | **−0,55** |
| Đen thiếu xe | sai chiều | **+0,39** |
| Ăn quân treo (policy) | rank 30/30 | **rank 1–4** |

### Dữ liệu

| Bộ | Ván | Vị trí | Ghi chú |
|----|-----|--------|---------|
| Tribui27 | 628 | 35.997 | ván thật của Tribui27, Elo ~700 |
| peer | 2.146 | 126.363 | pool đối thủ cùng trình độ (Elo 484–683, 2026) |
| Gộp | 2.774+ | **301.207** | tribui27 + peer + gm_endgames |
| Quân lực tổng hợp | — | 24.000–32.000 | tự sinh từ FEN trong dataset |

### Kế hoạch còn lại

1. Tiếp tục vòng RL định kỳ (self-play + thầy Stockfish) từ
   `checkpoints/sf_distill_best.pt`, buffer sạch; giữ guard: eval tụt là dừng
   và khôi phục snapshot `sf_distill_best.pt`.
2. Nếu còn thời gian: tăng dữ liệu chưng cất (depth 10–12, thêm 50k–100k vị trí)
   hoặc thêm đầu ra policy đầy đủ 4672 nước thay vì chỉ top-4.
3. Định kỳ: `diag_material.py` (quân lực còn không?) + `measure_value.py`
   (value có bão hoà không?) → xuất bản mới (HTML + ONNX + parity + push).

---

## 18. Audit luật cờ vua (FIDE) — cái nào đã có, cái nào không

`python-chess` là bộ sinh nước/kiểm tra luật; phần tự viết chỉ là *biểu diễn*
và *kết thúc ván*. Đã kiểm bằng `test_rules.py` + `test_encoding.py`.

| Luật | Trạng thái | Ghi chú |
|------|-----------|---------|
| Di chuyển 6 loại quân, không tự chiếu | ✅ đúng | python-chess sinh nước; MCTS chỉ lấy từ `legal_moves` |
| Chiếu / chiếu hết | ✅ đúng | `cheap_terminal_value` = -1 cho bên bị chiếu; test khớp `outcome()` |
| Pat (stalemate) | ✅ đúng | = 0 |
| Thiếu quân / vị trí chết (dead position) | ✅ đúng | `is_insufficient_material()` |
| Luật 50 nước / không tiến triển | ✅ đúng | Mặc định `no_progress_plies=60` (rút gọn để chặn shuffle); đổi `100` nếu muốn đúng FIDE 50-move |
| Nhập thành | ✅ đúng luật | python-chess kiểm tra vua/xe chưa đi, ô trống, không đi qua/kết thúc trong chiếu |
| En passant | ✅ đúng luật | python-chess; ô đích được mã hoá như nước thường |
| Phong cấp hậu + 3 phong cấp dưới | ✅ đúng | encoding 9 plane riêng; round-trip test qua `test_encoding.py` |
| Bên đang đi | ✅ đã sửa | plane 12 (chế độ base) / plane 19 (extended) |
| Quyền nhập thành | ⚠️ chỉ đầy đủ khi `extended_state=True` | 4 plane riêng (14–17) |
| Ô en passant | ⚠️ chỉ đầy đủ khi `extended_state=True` | plane 18 |
| Lặp 3 lần (FIDE) / 5 lần | ✅ đúng | `detect_repetition=True`, `repetition_count=3`; đi kèm `avoid_repetition=True` để tránh z=0 toàn bộ |
| Đề nghị hoà / đầu hàng / hết giờ | ❌ không mô hình hoá | vô nghĩa trong self-play (không có đối thủ con người) |
| Chess960 | ❌ không hỗ trợ | encoding nhập thành giả định vua đi e1→g1/c1 |

**Kết luận:** luật đi nước và kết quả ván là đúng. Checkpoint hiện tại dùng
`extended_state=True` (20 kênh) nên đủ thông tin side-to-move, quyền nhập
thành, en passant.

## 19. Hướng cải tiến tiếp theo

- Batch hoá MCTS (gọi mạng một lần cho nhiều leaf) → tăng tốc đáng kể.
- Tăng `num_simulations` khi đánh trong `brain.html` (40 → 100+) → nhìn sâu
  hơn, thấy mate-in-3/fork/pin.
- Thầy depth 12–14, dày hơn; thêm data ván thật (càng nhiều càng tốt —
  script nhận nhiều `--data` một lúc).
- Bài tập cờ tàn riêng (endgame tablebase-style) — hiện chưa có.
- Đấu với engine bên ngoài qua UCI để đo trình độ thật (Elo khách quan).
- Lịch sử huấn luyện chi tiết: xem `git log` — mỗi mẻ train/export đều là
  một commit riêng với số liệu trong message.


---

## 18. App Android (native, nhanh hơn brain.html)

- Thư mục `android/`: app Java thuần (không WebView) dùng **ONNX Runtime** chạy
  `assets/model.onnx` (batch 1) + `assets/model_b8.onnx` (batch 8) — export từ
  `checkpoints/sf_distill_best.pt` (bản 1.3, 29/12/2026) bằng `export_onnx.py`
  (Conv+BN đã gộp, float32, ~3,8 MB/model), luật cờ đầy đủ + MCTS native +
  giao diện bàn cờ.
- Tăng tốc (bản `7d59c04`):
  - **Batch 8 lá MCTS / 1 lần gọi mạng** (virtual loss): giảm mạnh số lần gọi ONNX.
  - **XNNPACK tự chọn lúc khởi động**: thử session XNNPACK, kiểm tra kết quả khớp CPU,
    benchmark batch 8; nếu nhanh hơn và đúng thì dùng, ngược lại fallback CPU.
  - Model xuất **static batch** (1 và 8) tránh lỗi dynamic-M của Gemm trong XNNPACK.
  - Sinh nước đi + kiểm tra hợp lệ tối ưu (make/unmake trên mảng scratch, không cấp phát
    Chess mới cho từng nước thử).
- Chế độ AI: **Thuật toán** (alpha-beta + quiescence sâu 3, mặc định) · **Thuật toán
  sâu** (sâu 4) · **Tự sửa** / **Tự sửa sâu** (policy sinh nháp → phê bình → sửa
  dần, có trace từng vòng) · Policy (1 forward) · MCTS 8/16/32/64/128/256/512 · MCTS theo thời
  gian (1/2/5 giây) · MCTS ∞. Có chọn cầm Trắng/Đen, đi lại, phong cấp, ghi log
  suy luận + PV + thông tin nút/EP/batch.
- **Chế độ Chess.com** (nút `Chess.com` trong app): WebView mở chess.com, script
  `assets/chess_com_monitor.js` tự đọc **FEN + lượt đi + người chơi + bàn lật**:
  ưu tiên FEN đầy đủ từ `board.game`/attributes; fallback DOM dựng thế cờ, suy ra
  quyền nhập thành, lượt đi từ `data-turn`/`game`/đồng hồ đang chạy (class +
  `aria-label`/`data-color`), người chơi từ `game.getOrientation()` hoặc class
  `flipped`/orientation. Java kiểm tra tính hợp lệ của lượt (`plausibleTurn`, tự lật
  w/b nếu bên không đi đang bị chiếu), bỏ qua gợi ý và báo "Lượt đối thủ — chờ bạn"
  khi chưa tới lượt người chơi; khi tới lượt mới vẽ mũi tên 3 nước tốt nhất + eval +
  top/PV (mũi tên tự xoay theo bàn lật). Chế độ mặc định là Thuật toán alpha-beta;
  có thể chọn Thuật toán sâu/Tự sửa/Tự sửa sâu/Policy/MCTS 16–256/MCTS ∞ và bật/tắt gợi ý. Không tự
  động đi quân. App cờ local cũng có `MCTS ∞` (bấm `Dừng & đi` để chốt nước tốt nhất
  hiện tại). Đây là app đồng hành dùng WebView, không sửa APK chính thức của chess.com.
- APK được **ký cố định** bằng `android/chessbrain.jks` (keystore side-load, mật khẩu
  `chessbrain123`/alias `chessbrain`) nên các bản sau cài đè lên bản trước không cần gỡ
  (riêng bản debug cũ trước `a9a4b80` phải gỡ một lần).
- Build tự động bằng GitHub Actions (`.github/workflows/android.yml`): mỗi lần push
  thay đổi trong `android/` sẽ build APK và cập nhật release:
  https://github.com/NoSleep-Tri/chess-self-learning-engine/releases/tag/android-latest
- Export lại model: `python export_onnx.py` (mặc định từ
  `checkpoints/sf_distill_best.pt`, lấy cấu hình từ `checkpoints/boost_full.pt`,
  xuất cả `model.onnx` B=1 và `model_b8.onnx` B=8), sau đó commit
  `android/.../assets/model*.onnx`. Build release bằng `gradle assembleRelease`.
- Version: `versionCode 7` / `versionName "1.6"` (31/12/2026): thêm chế độ **Tự sửa**
  (nháp → phê bình → sửa dần) vào app local, Chess.com và `brain.html`, kèm trace
  từng vòng trong dòng suy luận; giữ Thuật toán alpha-beta làm mặc định và giữ tư
  duy giữ quân; model giữ nguyên `sf_distill_best.pt` (iteration 1116).
