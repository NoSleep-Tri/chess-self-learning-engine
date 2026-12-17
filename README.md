# AlphaZero Chess — Engine tự học từ đầu (không dataset, không bài giảng)

Engine cờ vua tự học hoàn toàn bằng **self-play reinforcement learning**:
AI chơi với chính nó, dùng MCTS để khám phá, dùng mạng neural để đánh giá
và chọn nước, rồi huấn luyện lại trên chính các ván nó đã chơi. Lặp lại vô hạn.

> **Không có dataset, không có file mở đầu (opening book), không có bài giảng,
> không có weight có sẵn.** `python-chess` chỉ đóng vai trò *bộ luật* (sinh
> nước hợp lệ, xác định thắng/thua), không phải nguồn tri thức cờ vua.

---

## 1. Kiến trúc tổng thể

```
                    ┌──────────────┐
                    │  Bàn cờ mới  │
                    └──────┬───────┘
                           │
        ┌──────────────────▼──────────────────┐
        │  MCTS (mỗi nước, N simulations)     │◄─────┐
        │  - selection theo PUCT              │      │
        │  - expansion bằng mạng neural       │      │
        │  - backup giá trị (đảo dấu)         │      │
        └──────────────────┬──────────────────┘      │
                           │ phân phối visit counts  │
              ┌────────────▼────────────┐            │
              │ Chọn nước (temperature) │            │
              └────────────┬────────────┘            │
                           │                        │
                  ┌────────▼────────┐                │
                  │ Kết thúc ván?   │── chưa ────────┘
                  └────────┬────────┘
                           │ xong
              ┌────────────▼─────────────┐
              │ Gán value target (z) cho │
              │ mọi vị trí trong ván     │
              └────────────┬─────────────┘
                           │
              ┌────────────▼─────────────┐
              │   Replay buffer          │
              └────────────┬─────────────┘
                           │
              ┌────────────▼─────────────┐
              │ Train mạng (policy+value)│
              │  L = CE(π, p) + (z-v)²   │
              └────────────┬─────────────┘
                           │
              ┌────────────▼─────────────┐
              │ Checkpoint + (tuỳ chọn)  │
              │ so sánh với model cũ     │
              └────────────┬─────────────┘
                           └──► lặp lại từ đầu
```

### Các file

| File | Vai trò |
|------|---------|
| `config.py` | Mọi hyperparameter, parse CLI, lưu/đọc config JSON |
| `chess_game.py` | Biểu diễn bàn cờ → planes; mã hoá/giải mã nước (4672) |
| `network.py` | Residual CNN + 2 head: policy (4672 logits), value (scalar) |
| `mcts.py` | Cây MCTS, PUCT, expansion, backup, Dirichlet noise |
| `self_play.py` | Sinh một ván tự chơi, tạo training examples |
| `trainer.py` | Replay buffer, training step, save/load checkpoint |
| `evaluate.py` | Đấu giữa 2 model (dùng cho gating) |
| `train.py` | Vòng lặp chính: self-play → train → checkpoint → lặp |
| `test_encoding.py` | Kiểm tra round-trip mã hoá nước |
| `play.py` | Con người đấu với model đã học qua terminal |

---

## 2. Biểu diễn bàn cờ (input)

Mỗi vị trí được mã thành **14 kênh 8×8**, luôn theo góc nhìn của bên đang đi
(để mạng không cần học thêm "ai đang đi"):

- 6 kênh: quân mình (pawn, knight, bishop, rook, queen, king)
- 6 kênh: quân đối phương
- 1 kênh: vị trí đã lặp lại hay chưa (`use_repetition_plane`, mặc định tắt vì tốn CPU)
- 1 kênh: halfmove clock / 100 (thông tin tiến triển của ván)

Nếu `history = H`, input là **14·H** kênh gồm H vị trí gần nhất. Mặc định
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
input (14·H, 8, 8)
   │
 conv 3×3 → BN → ReLU  (C filter)
   │
 [ResidualBlock × B]    (conv-BN-ReLU-conv-BN + skip)
   │
   ├── policy head: conv1×1 → 2 kênh → flatten → Linear → 4672 logits
   └── value head:  conv1×1 → 1 kênh → flatten → Linear → ReLU → Linear → tanh
```

Config nhỏ (CPU, demo): `C=32, B=2`. Config lớn hơn: `C=64, B=5` (mặc định).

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
nước đầu, sau đó `τ = 0` (chọn nước thăm nhiều nhất).

## 6. Hàm loss

```
L = CE(π_target, p_logits) + (s·z - v)²
```

- `π_target`: phân phối visit counts của MCTS.
- `z`: kết quả ván (+1 thắng, -1 thua, 0 hoà), quy đổi theo bên đã đi nước đó.
- `s = value_label_scale` (mặc định 0.9): **làm mềm nhãn value** khi tính loss
  (áp cho cả buffer cũ lẫn mới). Tanh với nhãn ±1 bị đẩy bão hoà → mạng
  "lúc nào cũng chấm mình thắng"; nhãn ±0.9 giữ gradient còn chỗ thở.
- `v`: đầu ra value head.
- Optimizer Adam, weight decay, learning rate giảm dần theo số iteration.

**Không có ground-truth nào từ con người** — π và z đều tự sinh ra từ self-play.

## 7. Checkpoint & chạy liên tục

Mỗi iteration lưu:

- `checkpoints/latest.pt` — luôn cập nhật (dùng để resume); là file **duy nhất** chứa replay buffer
- `checkpoints/best.pt` — model tốt nhất (nếu bật gating), không chứa buffer cho nhẹ
- `checkpoints/iter_XXXXX.pt` — snapshot theo số iteration, không chứa buffer, chỉ giữ tối đa `max_snapshots` (mặc định 5) file gần nhất
- `checkpoints/config.json` — cấu hình đã dùng

> Vì sao phải tách như vậy: buffer 20.000 examples nặng ~470 MB/file. Bản đầu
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

## 8. Hướng dẫn chạy

```powershell
# Cài đặt (đã làm)
python -m pip install torch python-chess numpy

# Kiểm tra pipeline trong 1 ván
python train.py --smoke-test

# Kiểm tra mã hoá nước
python test_encoding.py

# Chạy huấn luyện vô hạn (cấu hình mặc định)
python train.py

# Chạy cấu hình nhẹ để thấy kết quả sớm trên CPU
python train.py --num-simulations 10 --games-per-iteration 2 --num-blocks 2 --num-channels 32 --temp-moves 8

# Bật đối chiếu: chỉ giữ model mới nếu thắng model cũ (>55%)
python train.py --use-gating --eval-games 4 --eval-simulations 10

# Tiếp tục từ checkpoint
python train.py --resume-from checkpoints/latest.pt

# Đấu thử với AI (sau khi có checkpoint)
python play.py --checkpoint checkpoints/best.pt --simulations 50 --human white
```

Log vừa in ra màn hình vừa ghi vào `train.log`.

---

## 9. Tuning cho máy không GPU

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
| `opening_random_plies` | đi ngẫu nhiên N nước đầu ván self-play (đa dạng thế cờ) | 6 | 4–8 |
| `truncated_label` | nhãn cho ván chạm `max_plies` chưa phân định: `material` = chấm theo quân lực (giữ dữ liệu, nhãn cân bằng ~0), `draw` = gán hoà 0, `discard` = bỏ dữ liệu ván | material | material |
| `extended_state` | thêm kênh side-to-move, nhập thành, en passant | False | True (train lại từ đầu) |
| `fresh_buffer` | khi resume bỏ buffer cũ, chỉ giữ weight | False | False (chỉ bật 1 lần để xả nhãn hoà giả) |

Mẹo:
- Để máy chạy hết công suất, tăng `num_threads` tới số core vật lý.
- Muốn hội tụ nhanh hơn: giảm `num_simulations` nhưng tăng `games_per_iteration`
  → nhiều dữ liệu hơn, mỗi nước kém sâu đi một chút.
- `temp_moves` lớn → nhiều nước ngẫ nhiên đầu ván → đa dạng dữ liệu nhưng
  ván dài. Giảm xuống 8–15 để ván ngắn hơn.

## 10. Kỳ vọng thực tế

- Đây là AlphaZero thu nhỏ. Trên CPU, bạn sẽ thấy **loss policy giảm dần**,
  ván đấu ngắn dần, và AI dần ưu tiên các nước hợp lý (ăn quân, chiếu, phát
  triển) thay vì nước ngẫ nhiên.
- Để đạt trình độ cao cần rất nhiều iteration (hàng ngàn giờ CPU), mạng lớn
  và nhiều simulations. Engine này cho phép chạy liên tục + checkpoint nên bạn
  cứ để nó chạy và quay lại xem `best.pt` sau vài giờ/ngày.
- Nếu có GPU sau này, chỉ cần đổi `device` và tăng `num_channels/num_blocks`;
  phần còn lại giữ nguyên.

## 11. Đọc log & xử lý ván bị lặp

Log mỗi iteration có dạng:

```
ván 1/2: {'plies': 94, 'result': -1, 'reason': 'CHECKMATE'} | examples=94
train: {'policy_loss': 7.89, 'value_loss': 0.10, 'total_loss': 7.99, 'steps': 13}
```

- `policy_loss` giảm dần theo thời gian → mạng đang học được phân phối của MCTS.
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
  tính loss (mục 6), và `opening_random_plies` tạo đa dạng thế cờ. Buffer đầy
  xả theo FIFO, dùng `--fresh-buffer` **một lần** nếu buffer cũ đã bị nhiễm
  nhãn xấu; các lần chạy sau bỏ cờ này và kèm `--save-buffer` như thường.
- **`avoid_repetition` có 3 lớp**: (1) cấm quay lại vị trí đã thấy (`_transposition_key`),
  (2) cấm hoàn tác nước mình ngay trước, (3) cấm đi lại cùng cặp ô `from→to`
  lần thứ 3 trở đi, và cấm quay lại cùng một *bố trí quân* (`board_fen`).
  Lớp (3) là thứ cuối cùng dập được kiểu `Bb2↔Bc1` kéo dài 60 nước.
- **Nếu ván vẫn kéo tới `max_plies`**: đó là hành vi "kéo dài để lấy hoà thay vì
  thua" (hoà = 0 > thua = -1). `no_progress_plies` là hàng rào chặn shuffle:
  quá 60 plies không bắt quân/không đi tốt thì hoà. Giảm xuống `40` nếu muốn
  dứt khoát hơn, tăng `100` nếu muốn đúng luật FIDE 50 nước.

## 12. Audit luật cờ vua (FIDE) — cái nào đã có, cái nào không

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

**Kết luận:** luật đi nước và kết quả ván là đúng. Hai điểm từng thiếu là
*thông tin đầu vào* (side-to-move, castling rights, en passant) — giờ đã có.
Nếu dùng `extended_state=True`, input là 20 kênh và **phải huấn luyện lại từ đầu**
(checkpoint 14 kênh cũ vẫn dùng được với cấu hình mặc định).

## 13. Hướng cải tiến tiếp theo

- Batch hoá MCTS (gọi mạng một lần cho nhiều leaf) → tăng tốc đáng kể.
- Mặc định `extended_state=True` + `history ≥ 2` khi đã có đủ tài nguyên.
- Đấu với engine bên ngoài qua UCI để đo trình độ thật (vd `evaluate.py`
  đấu với chính Stockfish làm thầy — đánh giá Elo khách quan).

## 14. Gói bộ não AI thành 1 file HTML

```powershell
python export_html.py
```

Sinh ra `brain.html` (~2,5 MB) chứa toàn bộ trọng số của checkpoint mới nhất
(`checkpoints/best.pt`, gộp BatchNorm + lượng tử int16) cùng bộ luật cờ,
MCTS và giao diện đấu cờ tự chứa. Mở file bằng trình duyệt là đấu ngay với
AI, không cần PyTorch hay mạng. Huấn luyện thêm xong thì chạy lại lệnh trên
để cập nhật; sau đó `git add brain.html` → commit → push để bản trên GitHub
cũng được cập nhật.

## 15. Chẩn đoán độ tự tin của value head (`measure_value.py`)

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

- **`value_label_scale = 0.9`** (xem mục 6): làm mềm nhãn ±1 → ±0.9 ngay
  lúc tính loss, chặn tanh bão hoà. Áp đồng nhất cho buffer cũ lẫn mới
  nên không cần `--fresh-buffer` khi nâng cấp.
- **`truncated_label = "material"`** (mục 11): thống kê log cho thấy 82%
  ván self-play chạm `max_plies` bị *bỏ* (0 ván kết thúc bằng lặp/pat/hoà
  tự nhiên) → value head chỉ thấy nhãn ±1, không bao giờ thấy nhãn 0.
  Nay ván cắt được chấm theo quân lực: cân bằng → 0, hơn thua rõ → ±.
- Mục tiêu hợp lý: thế khởi điểm gần 0 (cờ mới bắt đầu thì không bên
  nào hơn), tỉ lệ `|v|>0,9` giảm rõ, vẫn giữ được tín hiệu thắng/thua
  (không phải kéo mọi thứ về 0).

## 16. Thầy Stockfish (imitation learning)

"Học phải có thầy": tự chơi không thì mạng tiến chậm (mất hàng nghìn iteration
mới biết nhìn nước ăn quân). `teacher.py` dùng **Stockfish** để chấm bài các
vị trí self-play, mạng học bắt chước thầy — vẫn tự chơi, tự học như cũ, thầy
chỉ thêm tín hiệu chất lượng cao (kiểu Expert Iteration).

### Cài thầy (1 lần)

```powershell
# Tải bản chính thức từ GitHub release của Stockfish (vd sf_19):
# https://github.com/official-stockfish/Stockfish/releases
# Giải nén file exe vào thư mục stockfish/ (đã nằm trong .gitignore)
```

### Chạy

```powershell
# Mẻ khởi động: chơi nhanh vài ván, thầy chấm 600 vị trí rồi train
python teacher.py --positions 600 --games 6

# Huấn luyện có thầy (mỗi 3 iteration, thầy chấm 64 vị trí từ ván vừa chơi)
python train.py --resume-from checkpoints/latest.pt --save-buffer `
  --teacher-stockfish stockfish/stockfish.exe --teacher-every 3 `
  --teacher-positions 64 --teacher-depth 12
```

### Thầy chấm như thế nào

- Lấy ngẫu nhiên `teacher_positions` vị trí trong các ván self-play vừa chơi.
- Stockfish phân tích `depth=12` (tuning bằng `--teacher-depth`), `multipv=4`.
- **Policy target** = softmax trên điểm centipawn (`teacher_tau=50`) của 4 nước
  tốt nhất thầy tìm được → mạng học "nước nào hay theo thầy".
- **Value target** = `tanh(cp / 400)`: ±100cp ≈ 0,24 · ±400cp ≈ 0,76 ·
  chiếu hết ≈ ±1 → đánh giá của thầy, quy về bên đang đi.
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

> Lưu ý: máy yếu thì giảm `teacher_depth` xuống 10–11 hoặc tăng
> `teacher_every` lên 5–10. Thầy tốn CPU cả trong lúc self-play chạy —
> nếu máy chỉ có 4 nhân, giữ `Threads=2` cho Stockfish như mặc định.
