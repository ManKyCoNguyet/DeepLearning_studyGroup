# Pool Drowning Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/monika125/deep-learning-based-drowning-detection)
[![Experiment Tracking](https://img.shields.io/badge/Tracking-W%26B-FFBE00)](https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection)
[![Demo](https://img.shields.io/badge/Demo-Gradio-FF7C00)](demo/app.py)

> **Hệ thống thị giác máy tính phát hiện hai trạng thái — `Swimming` và `Drowning` — trong ảnh và video hồ bơi.**  
> Đồ án kết hợp dữ liệu theo nguồn video, đánh giá chéo chống rò rỉ, tối ưu siêu tham số và phân tích ablation để lựa chọn mô hình không chỉ chính xác mà còn phù hợp cho ứng dụng gần thời gian thực.

---

## Nội dung

- [Bối cảnh và mục tiêu](#bối-cảnh-và-mục-tiêu)
- [Nội dung nghiên cứu](#nội-dung-nghiên-cứu)
- [Kết quả nổi bật](#kết-quả-nổi-bật)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Dataset](#dataset)
- [Cài đặt](#cài-đặt)
- [Chạy demo](#chạy-demo)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Phân công](#phân-công)
- [Kết quả và giới hạn](#kết-quả-và-giới-hạn)

---

## Bối cảnh và mục tiêu

Đuối nước có thể xảy ra nhanh và khó nhận biết trong môi trường bể bơi. Đồ án xây dựng một pipeline phát hiện đối tượng nhằm hỗ trợ giám sát bằng camera, nhận diện dấu hiệu nguy hiểm sớm và tạo nền tảng cho các hệ thống cảnh báo trợ giúp.

### Câu hỏi nghiên cứu

- **RQ1:** Kiến trúc nào cân bằng tốt nhất giữa độ chính xác và tốc độ trên bài toán phân loại `Swimming` / `Drowning`?
- **RQ2:** Những thành phần nào có đóng góp quan trọng nhất: pretrained weights hay data augmentation?

### Phạm vi

Hệ thống hiện là một công cụ phân tích/demo học thuật; nó **không thay thế nhân viên cứu hộ, giám sát trực tiếp hoặc hệ thống cảnh báo an toàn chuyên dụng**.

---

## Nội dung nghiên cứu

### So sánh 4 mô hình

| Mô hình | Họ kiến trúc | Vai trò trong đồ án |
|---|---|---|
| **SSD300** | One-stage, VGG-16 | Ứng viên cân bằng tốc độ–độ chính xác |
| **YOLOv3** | One-stage | Baseline one-stage phục vụ so sánh tốc độ |
| **Faster R-CNN** | Two-stage | Baseline độ chính xác cao, chi phí suy luận lớn |
| **DETR** | Transformer | Tiếp cận dựa trên attention/end-to-end detection |

### Quy trình thí nghiệm

```mermaid
flowchart LR
    A["Dữ liệu thô"] --> B["Audit & mapping video"]
    B --> C["Chuẩn hóa COCO"]
    C --> D["Video-group split"]
    D --> E["3-Fold Cross Validation"]
    E --> F["Optuna TPE"]
    F --> G["Xác nhận 3-fold"]
    G --> H["So sánh RQ1"]
    H --> I["Ablation RQ2"]
    I --> J["Đánh giá Test khóa"]
```

Mọi hoạt động tuning, lựa chọn checkpoint và đánh giá ứng viên đều dùng **Development**. Tập Test chỉ được sử dụng tại bước đánh giá cuối cùng theo giao thức khóa trước, nhằm giảm nguy cơ rò rỉ dữ liệu.

---

## Kết quả nổi bật

> Các số liệu dưới đây là kết quả 3-fold Group-aware Cross Validation trên Development; không phải kết quả đánh giá Test.

### RQ1 — So sánh mô hình

| Mô hình | mAP@50:95 | mAP@50 | Precision | Recall | F1 | FPS |
|---|---:|---:|---:|---:|---:|---:|
| **SSD300** | **0.2994 ± 0.0232** | **0.5888 ± 0.0580** | 0.5202 ± 0.0389 | 0.6591 ± 0.0561 | 0.5799 ± 0.0292 | **49.38** |
| Faster R-CNN | 0.2821 ± 0.0374 | 0.5794 ± 0.0801 | 0.4367 ± 0.0520 | **0.7228 ± 0.0430** | 0.5438 ± 0.0497 | 11.32 |
| DETR | 0.2992 ± 0.0647 | 0.5278 ± 0.0874 | 0.4432 ± 0.1248 | 0.6618 ± 0.0356 | 0.5260 ± 0.1051 | 21.03 |
| YOLOv3 | 0.1966 ± 0.0265 | 0.4141 ± 0.0465 | 0.5726 ± 0.0913 | 0.4467 ± 0.0371 | 0.4999 ± 0.0470 | 13.56 |

**Nhận định:** SSD300 đạt mAP@50:95 cao nhất trong bốn mô hình, đồng thời là mô hình nhẹ hơn và nhanh nhất (~49 FPS trên Tesla T4). Vì vậy SSD300 được chọn làm mô hình gốc cho RQ2.

### RQ2 — Ablation trên SSD300

| Biến thể | mAP@50:95 | mAP@50 | Precision | Recall | F1 | Δ mAP@50:95 |
|---|---:|---:|---:|---:|---:|---:|
| **Full** | **0.3006 ± 0.0275** | **0.5908 ± 0.0625** | 0.5298 ± 0.0454 | **0.6748 ± 0.0450** | **0.5926 ± 0.0366** | — |
| No Augmentation | 0.2756 ± 0.0297 | 0.5542 ± 0.0552 | 0.5325 ± 0.0700 | 0.6429 ± 0.0234 | 0.5800 ± 0.0366 | **-0.0250** |
| Scratch | 0.0235 ± 0.0060 | 0.0959 ± 0.0234 | 0.1236 ± 0.0489 | 0.1866 ± 0.0608 | 0.1382 ± 0.0216 | **-0.2771** |

Kết quả cho thấy pretrained COCO weights đóng góp quyết định, trong khi data augmentation cũng giúp cải thiện mAP và khả năng tổng quát hóa.

---

## Kiến trúc hệ thống

- **Data layer:** kiểm kê ảnh, ánh xạ `image_id → video_id`, chuẩn hóa COCO.
- **Split layer:** giữ toàn bộ frame của một video trong cùng fold hoặc tập Test.
- **Model adapters:** SSD300, YOLOv3, Faster R-CNN và DETR cùng dùng một pipeline dữ liệu/đánh giá thống nhất.
- **Training layer:** lịch huấn luyện, early stopping, checkpoint riêng cho từng fold.
- **Tuning layer:** Optuna TPE, MedianPruner và giới hạn ngân sách chạy.
- **Evaluation layer:** COCO mAP, precision, recall, F1 và latency/FPS.
- **Demo layer:** Gradio hỗ trợ dự đoán trên ảnh và video.
- **Tracking layer:** W&B lưu cấu hình, metric và artifact theo Experiment ID.

---

## Dataset

Dataset được lưu trữ trên Kaggle:

**https://www.kaggle.com/datasets/monika125/deep-learning-based-drowning-detection**

Sau khi kiểm tra chất lượng:

| Chỉ tiêu | Giá trị |
|---|---:|
| Ảnh trong inventory | 2.000 |
| Ảnh đã xác minh và đưa vào COCO | 1.355 |
| Tổng annotation | 1.461 |
| Drowning bbox | 715 |
| Swimming bbox | 746 |
| Số video candidate | ~90 |
| Kích thước ảnh phổ biến | 640 × 640 |

### Quy tắc chống data leakage

1. Frame cùng một `video_id` phải nằm cùng một partition.
2. Test được tách theo video trước khi thực hiện tuning.
3. 645 ảnh chưa xác minh nguồn video không được đưa vào split.
4. Annotation được lưu theo COCO `[x, y, w, h]`; adapter riêng sẽ chuyển sang định dạng mô hình.
5. Không dùng Test để chọn epoch, threshold, checkpoint hoặc biến thể.

Chi tiết dữ liệu tại [data/README.md](data/README.md). Mô tả dữ liệu và EDA tại [reports/eda_summary.md](reports/eda_summary.md).

---

## Cài đặt

### Yêu cầu

- Python 3.10 trở lên
- PyTorch / torchvision tương thích GPU
- CUDA khuyến nghị cho huấn luyện

### Tạo môi trường

```bash
python -m venv .venv
```

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Cài đặt dependencies:

```bash
pip install -r requirements.txt
pip install av
```

Tải dataset theo hướng dẫn trong [data/README.md](data/README.md).

---

## Chạy demo

Demo Gradio hiện hỗ trợ SSD300 trên ảnh và video:

```bash
python demo/app.py
```

Sau đó mở `http://127.0.0.1:7860`.

Checkpoint demo nằm ngoài GitHub vì dung lượng lớn:

```text
experiments/ssd300/rq1/ssd300_rq1_f2_s42_20261125-085445/best.pt
```

Xem hướng dẫn lấy checkpoint và tùy chọn dòng lệnh tại [demo/README.md](demo/README.md).

---

## Cấu trúc dự án

```text
sourcecode/
├── configs/          # Cấu hình baseline, Optuna và selected
├── data/             # Raw inventory, metadata, COCO, splits
├── demo/             # Demo Gradio SSD300
├── docs/             # API contracts và handoff matrix
├── experiments/      # Log, checkpoint metadata, kết quả từng mô hình
├── notebooks/        # Data audit, EDA và error analysis
├── reports/          # EDA, bảng, hình và artifact phân tích
├── src/              # Dataset, training, evaluation, tuning, models
└── tests/            # Dataset, split, metrics và model adapters
```

Tài liệu tham khảo:

- [configs/README.md](configs/README.md)
- [docs/API_CONTRACTS.md](docs/API_CONTRACTS.md)
- [docs/HANDOFF_MATRIX.md](docs/HANDOFF_MATRIX.md)
- [experiments/OPTUNA_WORKFLOW.md](experiments/OPTUNA_WORKFLOW.md)
- [notebooks/README.md](notebooks/README.md)
- [tests/README.md](tests/README.md)

---

## Phân công

| Thành viên | Trách nhiệm |
|---|---|
| Nghi | Dataset, mapping video, Faster R-CNN, split và metadata |
| Danh | SSD300, notebook thực nghiệm và demo Gradio |
| Phương | YOLOv3, pipeline training và đánh giá |
| Tiến | DETR, evaluator, metrics và error analysis |

---

## Kết quả và giới hạn

- Dataset nhỏ và không cân bằng đơn giản; phần lớn ảnh chỉ chứa một đối tượng.
- Trên 1.355 ảnh verified, bbox Drowning/Swimming gần cân bằng và 94,4% ảnh chỉ có một bbox.
- Bounding box trung vị chiếm khoảng 7,2% diện tích ảnh, nhưng vẫn có bounding box rất nhỏ.
- Demo hiện dự đoán từng khung hình độc lập, chưa theo dõi người qua thời gian.
- Nhãn có thể đảo qua lại giữa `Swimming` và `Drowning` giữa các frame của cùng một video.
- Kết quả được đo trên GPU Tesla T4; latency và FPS có thể khác trên thiết bị khác.
- Dự án phục vụ mục đích học thuật và nghiên cứu; chưa được chứng nhận cho ứng dụng cứu hộ thực tế.

---

## Truy vết thí nghiệm

- W&B Project: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection
- SSD300 experiment log: [experiments/ssd300/ssd300_experiment_log.csv](experiments/ssd300/ssd300_experiment_log.csv)
- RQ2 ablation: [experiments/ablation/rq2_ablation.csv](experiments/ablation/rq2_ablation.csv)
- Giao thức RQ2: [reports/rq2_protocol.md](reports/rq2_protocol.md)

<div align="center">

**Pool Drowning Detection – Object Detection Course Project**

</div>
