# Pool Drowning Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/monika125/deep-learning-based-drowning-detection)
[![Experiment Tracking](https://img.shields.io/badge/Tracking-W%26B-FFBE00)](https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection)
[![Demo](https://img.shields.io/badge/Demo-Gradio-FF7C00)](demo/app.py)

> **Đồ án thị giác máy tính phát hiện người bơi và người có dấu hiệu đuối nước trong ảnh hồ bơi.**  
> Dự án so sánh bốn kiến trúc phát hiện đối tượng, kiểm soát rò rỉ giữa các frame cùng video, tối ưu siêu tham số và phân tích ablation. Tốc độ suy luận được đo trên GPU; hệ thống hiện chưa phải giải pháp cứu hộ hay cảnh báo an toàn thực tế.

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
| **Faster R-CNN** | Two-stage | Mốc đối chiếu có recall cao nhưng tốc độ suy luận thấp |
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

> Bảng RQ1 dưới đây chỉ tổng hợp 3-fold Group-aware Cross Validation trên Development. Một số báo cáo mô hình có kết quả Test riêng; do chưa có bảng Test đồng nhất cho cả bốn kiến trúc, các kết quả đó không được trộn vào bảng so sánh này.

### RQ1 — So sánh mô hình

| Mô hình | mAP@50:95 | mAP@50 | Precision | Recall | F1 | Latency (ms/ảnh) | FPS | Tham số |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SSD300** | **0.2994 ± 0.0232** | **0.5888 ± 0.0580** | 0.5202 ± 0.0389 | 0.6591 ± 0.0561 | **0.5799 ± 0.0292** | **20.25 ± 0.13** | **49.38 ± 0.32** | **23.88M** |
| Faster R-CNN | 0.2821 ± 0.0374 | **0.5794 ± 0.0801** | 0.4367 ± 0.0520 | **0.7228 ± 0.0430** | 0.5438 ± 0.0497 | 88.31 ± 0.19 | 11.32 ± 0.03 | 41.30M |
| DETR | 0.2992 ± 0.0647 | 0.5278 ± 0.0874 | 0.4432 ± 0.1248 | 0.6618 ± 0.0356 | 0.5260 ± 0.1051 | 47.55 ± 0.29 | 21.03 ± 0.13 | 41.50M |
| YOLOv3 | 0.1966 ± 0.0265 | 0.4141 ± 0.0465 | **0.5726 ± 0.0913** | 0.4467 ± 0.0371 | 0.4999 ± 0.0470 | 73.72 | 13.56 | 61.53M |

Tốc độ được đo ở batch 1 trên Tesla T4; kích thước đầu vào theo cấu hình từng mô hình nên FPS là số liệu tham khảo trong thiết lập thí nghiệm này. SSD300 có mAP@50:95 trung bình cao nhất, nhưng rất sát DETR (0.2994 so với 0.2992); lựa chọn SSD300 còn dựa trên độ ổn định qua folds, số tham số thấp nhất và tốc độ suy luận cao nhất, không hàm ý chênh lệch mAP giữa SSD300 và DETR có ý nghĩa thống kê.

### RQ2 — Ablation trên SSD300

| Biến thể | mAP@50:95 | mAP@50 | Precision | Recall | F1 | Δ mAP@50:95 |
|---|---:|---:|---:|---:|---:|---:|
| **Full** | **0.3006 ± 0.0275** | **0.5908 ± 0.0625** | 0.5298 ± 0.0454 | **0.6748 ± 0.0450** | **0.5926 ± 0.0366** | — |
| No Augmentation | 0.2756 ± 0.0297 | 0.5542 ± 0.0552 | 0.5325 ± 0.0700 | 0.6429 ± 0.0234 | 0.5800 ± 0.0366 | **-0.0250** |
| Scratch | 0.0235 ± 0.0060 | 0.0959 ± 0.0234 | 0.1236 ± 0.0489 | 0.1866 ± 0.0608 | 0.1382 ± 0.0216 | **-0.2771** |

Trong ba fold, `Full` cao hơn `No Augmentation` 0.0250 mAP@50:95 và 0.0318 recall; `Scratch` thấp hơn `Full` 0.2771 mAP@50:95. Đây là kết quả mô tả theo giao thức ablation, ủng hộ vai trò của pretrained weights và augmentation trong các cấu hình đã thử; chưa phải kiểm định ý nghĩa thống kê.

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

Nguồn nghiên cứu gốc: [bài báo](https://www.mdpi.com/1424-8220/25/17/5552) và [kho dữ liệu của tác giả](https://github.com/Mibugi/Drowning-detection). Bản dữ liệu ban đầu có 2.000 ảnh và 2.650 bbox theo nhãn YOLO. Sau audit mapping, chỉ ảnh có nguồn video được xác minh mới được đưa vào bộ COCO dùng trong thực nghiệm:

| Chỉ tiêu | Giá trị |
|---|---:|
| Ảnh trong inventory | 2.000 |
| Ảnh đã xác minh và đưa vào COCO | 1.355 |
| Tổng annotation | 1.461 |
| Drowning bbox | 715 |
| Swimming bbox | 746 |
| Video ID được xác minh | 90 |
| Kích thước ảnh phổ biến | 640 × 640 |

Trong COCO, 1.355 ảnh có 1.461 bbox; 645 ảnh chưa xác minh nguồn video bị loại khỏi split. Phân bố bbox theo lớp gần cân bằng (Drowning 715, Swimming 746), nhưng 94,4% ảnh chỉ có một bbox và chỉ 29 ảnh có cả hai lớp.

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

- Bộ COCO thực nghiệm gồm 1.355/2.000 ảnh; 645 ảnh unresolved chưa được dùng do thiếu bằng chứng mapping video.
- Số bbox giữa hai lớp gần cân bằng, nhưng 94,4% ảnh chỉ chứa một bbox và chỉ 29 ảnh có đồng thời cả hai lớp; kết quả cảnh đông người vì vậy cần được diễn giải thận trọng.
- Bounding box trung vị chiếm khoảng 7,2% diện tích ảnh, nhưng vẫn có bounding box rất nhỏ.
- Demo xử lý từng khung hình độc lập, chưa theo dõi người qua thời gian hay đánh giá chuỗi hành động.
- Nhãn có thể đảo qua lại giữa `Swimming` và `Drowning` giữa các frame của cùng một video.
- Kết quả tốc độ được đo trên GPU Tesla T4; latency và FPS có thể khác đáng kể trên thiết bị và kích thước đầu vào khác.
- Dự án phục vụ mục đích học thuật và nghiên cứu; chưa được chứng nhận cho ứng dụng cứu hộ thực tế.

---

## Truy vết thí nghiệm

- W&B Project: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection
- SSD300 experiment log: [experiments/ssd300/ssd300_experiment_log.csv](experiments/ssd300/ssd300_experiment_log.csv)
- RQ2 ablation: [experiments/ablation/rq2_ablation.csv](experiments/ablation/rq2_ablation.csv)
- Giao thức RQ2: [reports/rq2_protocol.md](reports/rq2_protocol.md)
- Audit dữ liệu: [reports/data_audit.md](reports/data_audit.md), [reports/annotion_audit.md](reports/annotion_audit.md), [reports/eda_summary.md](reports/eda_summary.md)

<div align="center">

**Pool Drowning Detection – Object Detection Course Project**

</div>
