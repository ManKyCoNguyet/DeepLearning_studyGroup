# C04 – Review model factory và ma trận kiến trúc (TV3)

**Người review:** TV3  
**Ngày review:** 20/11/2026  
**Phạm vi:** `src/models/` (factory + 4 model), `configs/experiments.yaml`, cách `scripts/train.py`, `scripts/run_experiments.py`, `scripts/evaluate.py`, `scripts/visualize_filters.py` và `src/training/engine.py` gọi model.  
**Người nhận:** TV4 (owner experiment runner), TV2 (owner Small/Medium).

---

## 1. Kết luận

**Đạt.** Cả 4 model dùng chung một giao diện. Runner chọn model chỉ bằng tên trong config, **không cần sửa `train.py` riêng cho từng model**.

Có 4 góp ý cho TV4 (mục 5). Các góp ý này không chặn việc chạy EXP01–EXP04, nhưng nên sửa trước khi đánh giá cuối.

---

## 2. Giao diện chung của 4 model

| Tiêu chí (theo `docs/CONTRACT.md` mục 3) | small | medium | medium01 | large |
|---|---|---|---|---|
| Tạo bằng `build_model(name, num_classes=7)` | ✅ | ✅ | ✅ | ✅ |
| Constructor nhận `num_classes` | ✅ | ✅ | ✅ | ✅ |
| Input `[B,1,48,48]` → output logits `[B,7]` | ✅ | ✅ | ✅ | ✅ |
| Không softmax trong `forward()` | ✅ | ✅ | ✅ | ✅ |
| Có `model.features` và `model.classifier` | ✅ | ✅ | ✅ | ✅ |
| Dùng chung `conv_block()` từ `common.py` | ✅ | ✅ | ✅ | ✅ |

## 3. Cách kiểm tra

Chạy trên CPU với 32 ảnh giả `[1,48,48]`, 7 nhãn ngẫu nhiên:

1. Mỗi model chạy qua `fit()` của TV4 trong `src/training/engine.py` (2 epoch), lưu checkpoint, rồi tạo lại bằng `build_model()` và `load_state_dict()`.
2. Lấy lớp Conv2d cuối giống cách `visualize_last_conv_filters()` làm.
3. Đọc `configs/experiments.yaml` và tạo tên run giống `run_experiments.py`.
4. Chạy `pytest tests/`: 13/13 pass.

| Model | Số Conv2d | Tham số | Loss hữu hạn | Lưu/load checkpoint | Shape kernel conv cuối |
|---|---|---|---|---|---|
| small | 4 | 9,700,679 | ✅ | ✅ | (128, 128, 3, 3) |
| medium | 8 | 11,328,583 | ✅ | ✅ | (256, 256, 3, 3) |
| medium01 | 11 | 12,103,623 | ✅ | ✅ | (256, 256, 3, 3) |
| large | 16 | 20,410,439 | ✅ | ✅ | (512, 512, 3, 3) |

Đây chỉ là kiểm tra giao diện với dữ liệu giả, không phải kết quả huấn luyện.

## 4. Ma trận kiến trúc cho EXP01–EXP05

Tất cả run giữ cố định: seed 42, split Training / PublicTest / PrivateTest, Adam, weight decay 0.0001, batch 128, tối đa 40 epoch, early stopping patience 8 theo val loss, ReduceLROnPlateau, augmentation HorizontalFlip chỉ trên Training.

| Run | Tên run (runner sinh ra) | Model | Biến thay đổi so với EXP01 | Câu hỏi cần trả lời |
|---|---|---|---|---|
| EXP01 | `EXP01_small_baseline_seed42` | SmallCNN (2 block, 4 conv, 9.70M) | – (baseline) | Mốc so sánh |
| EXP02 | `EXP02_medium_architecture_comparison_seed42` | MediumCNN (3 block, 8 conv, 11.33M) | Kiến trúc: thêm 1 block | Thêm block có tốt hơn không? |
| EXP03 | `EXP03_medium01_depth_comparison_seed42` | Medium01CNN (3 block, 11 conv, 12.10M) | Kiến trúc: nhiều conv hơn trong block | So với EXP02: thêm conv cùng độ phân giải có giúp không? |
| EXP04 | `EXP04_large_capacity_comparison_seed42` | LargeCNN (4 block, 16 conv, 20.41M) | Kiến trúc: thêm block 512 + FC 2048 | Nhiều tham số hơn có còn hiệu quả hay overfit? |
| EXP05 | `EXP05_<best>_learning_rate_comparison_seed42` | Model tốt nhất theo PublicTest trong EXP01–04 | Chỉ đổi LR 0.001 → 0.0005 | Ảnh hưởng của learning rate |

Các cặp so sánh có ý nghĩa (chỉ khác 1 yếu tố):
- **EXP02 vs EXP03:** cùng 3 block, cùng channels, cùng classifier; chỉ khác số conv (8 → 11). Đây là cặp so sánh "độ sâu trong block" rõ nhất.
- **EXP03 vs EXP04:** thêm block thứ 4 và đổi classifier (1024 → 2048), nên thay đổi 2 thứ cùng lúc. Khi phân tích cần ghi rõ điều này.
- **EXP05 vs run cùng model ở EXP01–04:** chỉ khác LR.

## 5. Góp ý cho TV4

| # | File | Vấn đề | Đề xuất | Mức độ |
|---|---|---|---|---|
| 1 | `src/training/engine.py` (`fit`) | Checkpoint chỉ lưu `epoch`, `model_state_dict`, `best_val_loss`. Contract mục 4 yêu cầu thêm `config` và `model_name`. | Thêm `"model_name"` và `"config"` vào `torch.save(...)`. | Nên sửa |
| 2 | `scripts/evaluate.py`, `scripts/visualize_filters.py` | `--model` mặc định là `"small"`. Nếu quên truyền `--model` khi load checkpoint của large/medium01 sẽ bị lỗi `RuntimeError: Error(s) in loading state_dict` (đã thử). | Truyền `--model` đúng tên, hoặc đọc `model_name` từ checkpoint sau khi sửa #1. | Nên sửa |
| 3 | `configs/experiments.yaml` / `run_experiments.py` | Trường `augmentation: basic` có trong YAML nhưng runner không truyền sang `train.py`; `train.py` luôn dùng `augment=True`. Hiện không sai vì cả 5 run đều `basic`, nhưng trường này không có tác dụng. | Ghi chú trong YAML là chỉ để mô tả, hoặc truyền vào `train.py`. | Thấp |
| 4 | `configs/experiments.yaml` (EXP05) | `model: medium` vẫn là placeholder. | Sau EXP01–04, thay bằng model có val loss / Macro-F1 tốt nhất trên PublicTest rồi mới chạy. TV3 sẽ xác nhận model được chọn. | Theo kế hoạch |

Ghi chú thêm (không cần sửa): `docs/EXPERIMENT_PROTOCOL.md` mục 5 ghi tên checkpoint là `EXPxx_<model>_seed42_best.pt`, còn runner và contract dùng `EXPxx_<model>_<purpose>_seed42_best.pt`. Nên theo contract.

## 6. Lưu ý tài nguyên cho EXP04

Smoke test trên GTX 1650 4 GB, batch 128: LargeCNN dùng tối đa khoảng 1.6 GB, không OOM (chi tiết ở `TV3_models.md` mục 2.5). Nếu máy chạy EXP04 bị OOM, xem phương án trong cùng mục đó và ghi vào log run.
