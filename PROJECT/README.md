# Pool Drowning Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/monika125/deep-learning-based-drowning-detection)
[![Experiment Tracking](https://img.shields.io/badge/Tracking-W%26B-FFBE00)](https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection)
[![Demo](https://img.shields.io/badge/Demo-Gradio-FF7C00)](demo/app.py)

> **Phát hiện người bơi và người có dấu hiệu đuối nước trong khung hình hồ bơi bằng học sâu.**  
> Đồ án so sánh bốn kiến trúc phát hiện đối tượng, đánh giá theo nhóm video để hạn chế rò rỉ dữ liệu, và phân tích tác động của pretrained weights cùng data augmentation. Đây là nghiên cứu trên ảnh tĩnh, chưa phải hệ thống cứu hộ hay cảnh báo trực tiếp.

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

Giám sát an toàn tại hồ bơi gặp nhiều khó khăn do phản xạ ánh sáng, bọt nước, che khuất và góc quan sát. Đồ án ứng dụng học sâu để định vị và phân loại hai lớp `Drowning` và `Swimming` trên ảnh/khung hình, đồng thời đánh giá khả năng tổng quát hóa giữa các video nguồn.

### Câu hỏi nghiên cứu

- **RQ1:** Bốn kiến trúc SSD300, Faster R-CNN, YOLOv3 và DETR khác nhau thế nào về độ chính xác, độ bao phủ và tốc độ trong giao thức video-grouped cross-validation?
- **RQ2:** Data augmentation và trọng số tiền huấn luyện đóng góp thế nào vào hiệu quả SSD300?

### Phạm vi

Đây là nghiên cứu phát hiện đối tượng trên ảnh tĩnh. Hệ thống hỗ trợ nghiên cứu và minh họa, **không thay thế nhân viên cứu hộ, giám sát trực tiếp hoặc hệ thống cảnh báo an toàn chuyên dụng**.

---

## Nội dung nghiên cứu

### So sánh 4 mô hình

| Mô hình | Họ kiến trúc | Đặc điểm trong thí nghiệm |
|---|---|---|
| **SSD300** | One-stage, VGG-16, input 300 × 300 | Nhanh, ít tham số; được chọn cho RQ2 dựa trên Development |
| **YOLOv3** | One-stage, input 640 × 640 | Precision cao nhất trên Development; Recall thấp hơn |
| **Faster R-CNN** | Two-stage, ResNet-50-FPN | Recall cao; chi phí suy luận lớn |
| **DETR** | Transformer, input 640 × 640 | mAP gần SSD300 trên Development nhưng biến thiên giữa folds cao hơn |

### Quy trình thí nghiệm

```mermaid
flowchart LR
    A["Dữ liệu thô"] --> B["Truy vết video & audit"]
    B --> C["Lọc trùng, chuẩn hóa COCO"]
    C --> D["Test holdout theo video"]
    D --> E["Development 3-fold CV"]
    E --> F["Tuning & chọn cấu hình"]
    F --> G["So sánh RQ1"]
    G --> H["Ablation SSD300 - RQ2"]
    H --> I["Mở khóa và đánh giá Test"]
```

Toàn bộ frame từ một video được giữ trong cùng partition. Development được dùng để tuning và lựa chọn mô hình; Test được khóa trước khi đánh giá cuối.

---

## Kết quả nổi bật

> Kết quả được trình bày tách biệt theo hai giai đoạn: Development CV dùng để so sánh/chọn mô hình, còn Test được đánh giá sau khi khóa cấu hình và checkpoint.

### RQ1 — So sánh mô hình trên Development

| Mô hình | mAP@50:95 | mAP@50 | Precision | Recall | F1 | Latency (ms/ảnh) | FPS | Tham số |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SSD300** | **0.299 ± 0.023** | **0.589 ± 0.058** | 0.520 ± 0.039 | 0.659 ± 0.056 | **0.580 ± 0.029** | **20.25 ± 0.13** | **49.4 ± 0.3** | **23.88M** |
| Faster R-CNN | 0.282 ± 0.037 | 0.579 ± 0.080 | 0.437 ± 0.052 | **0.723 ± 0.043** | 0.544 ± 0.050 | 88.31 | 11.3 | 41.30M |
| DETR | 0.299 ± 0.065 | 0.528 ± 0.087 | 0.443 ± 0.125 | 0.662 ± 0.036 | 0.526 ± 0.105 | 47.6 ± 0.3 | 21.0 ± 0.1 | 41.50M |
| YOLOv3 | 0.197 ± 0.027 | 0.414 ± 0.047 | **0.573 ± 0.091** | 0.447 ± 0.037 | 0.500 ± 0.047 | 73.72 | 13.6 | 61.53M |

Các chỉ số là Mean ± Std qua ba fold Development. mAP dùng COCO evaluation; Precision, Recall và F1 được tính tại score ≥ 0.25, IoU ≥ 0.50. Latency đo ở batch 1 trên Tesla T4; SSD300 dùng ảnh 300 × 300, ba mô hình còn lại dùng 640 × 640. Nền tảng chạy cũng khác nhau giữa các mô hình, và latency Faster R-CNN/YOLOv3 là phép đo trên cấu hình đại diện, không có độ lệch chuẩn giữa folds; vì vậy FPS chỉ nên so sánh tương đối trong thiết lập của đồ án.

SSD300 và DETR gần như ngang nhau về mAP@50:95 trên Development (đều xấp xỉ 0.299); chênh lệch nhỏ hơn biến thiên giữa các fold. SSD300 được chọn cho RQ2 dựa trên tổ hợp tiêu chí: độ ổn định cao nhất, Recall lớp Drowning gộp đạt 0.764, ít tham số nhất và tốc độ cao nhất. Đây không phải kết luận rằng SSD300 có ưu thế độ chính xác có ý nghĩa thống kê.

### Đánh giá cuối trên Test

Test gồm 203 ảnh thuộc 24 video, với 244 đối tượng (119 Drowning, 125 Swimming). Cấu hình và checkpoint được khóa trước khi đánh giá. Bảng dưới tổng hợp kết quả Mean ± Std qua ba checkpoint/fold; Precision, Recall và F1 dùng score ≥ 0.25, IoU ≥ 0.50:

| Mô hình | Dev mAP@50:95 | Test mAP@50:95 | Test mAP@50 | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| SSD300 | 0.299 ± 0.023 | 0.287 ± 0.028 | 0.542 ± 0.027 | 0.513 ± 0.015 | 0.602 ± 0.061 | 0.553 ± 0.016 |
| **Faster R-CNN** | 0.282 ± 0.037 | **0.3470 ± 0.0119** | **0.6326 ± 0.0042** | 0.4616 ± 0.0302 | **0.6940 ± 0.0427** | **0.5544 ± 0.0347** |
| YOLOv3 | 0.197 ± 0.027 | 0.2599 ± 0.0438 | 0.5125 ± 0.0597 | **0.7121 ± 0.0995** | 0.4249 ± 0.1108 | 0.5256 ± 0.0913 |
| DETR | 0.299 ± 0.065 | 0.313 ± 0.049 | 0.514 ± 0.067 | 0.474 ± 0.124 | 0.628 ± 0.035 | 0.537 ± 0.094 |

Trên Test, Faster R-CNN đạt mAP cao nhất; YOLOv3 có Precision cao nhất nhưng Recall thấp nhất. Kết quả này được báo cáo riêng sau khi khóa giao thức, không dùng để quay lại chọn mô hình hay tinh chỉnh cấu hình.

### RQ2 — Ablation trên SSD300

| Biến thể | mAP@50:95 | mAP@50 | Precision | Recall | F1 | Δ mAP@50:95 |
|---|---:|---:|---:|---:|---:|---:|
| **Full** | **0.3006 ± 0.0275** | **0.5908 ± 0.0625** | 0.5298 ± 0.0454 | **0.6748 ± 0.0450** | **0.5926 ± 0.0366** | — |
| No Augmentation | 0.2756 ± 0.0297 | 0.5542 ± 0.0552 | 0.5325 ± 0.0700 | 0.6429 ± 0.0234 | 0.5800 ± 0.0366 | **-0.0250** |
| Scratch | 0.0235 ± 0.0060 | 0.0959 ± 0.0234 | 0.1236 ± 0.0489 | 0.1866 ± 0.0608 | 0.1382 ± 0.0216 | **-0.2771** |

Trong Development, `Full` cao hơn `No Augmentation` 0.0250 mAP@50:95; chênh lệch của augmentation nhỏ hơn độ biến thiên giữa folds. `Scratch` chỉ đạt 0.0235 ± 0.0060, thấp hơn rõ rệt `Full`, cho thấy pretrained weights có ảnh hưởng lớn hơn trong các cấu hình đã thử.

| Biến thể | Test mAP@50:95 | Test mAP@50 | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| **Full** | **0.2817 ± 0.0340** | **0.5488 ± 0.0286** | **0.5152 ± 0.0153** | **0.6011 ± 0.0509** | **0.5536 ± 0.0125** |
| No Augmentation | 0.2520 ± 0.0489 | 0.4954 ± 0.0147 | 0.4899 ± 0.0312 | 0.5533 ± 0.0376 | 0.5183 ± 0.0067 |
| Scratch | 0.0138 ± 0.0167 | 0.0431 ± 0.0352 | 0.0537 ± 0.0200 | 0.0956 ± 0.0512 | 0.0661 ± 0.0288 |

Trên Test, `No Augmentation` thấp hơn `Full` 0.0297 mAP@50:95; `Scratch` tiếp tục cho kết quả rất thấp. Báo cáo kết luận RQ2 được ủng hộ một phần: pretrained weights có tác động lớn, còn lợi ích của augmentation nhỏ hơn độ biến thiên giữa các folds. Kết luận này chỉ áp dụng cho SSD300 và các cấu hình đã thử, không phải kiểm định ý nghĩa thống kê.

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

Nguồn nghiên cứu gốc: [bài báo](https://www.mdpi.com/1424-8220/25/17/5552) và [kho dữ liệu của tác giả](https://github.com/Mibugi/Drowning-detection). Bản dữ liệu ban đầu có 2.000 ảnh và 2.650 bbox theo nhãn YOLO. Nhóm xác minh được 1.355 ảnh có video nguồn; sau khi loại ảnh unresolved và 4 ảnh trùng khác nguồn, bộ dữ liệu sạch cuối cùng có:

| Chỉ tiêu | Giá trị |
|---|---:|
| Ảnh trong inventory | 2.000 |
| Ảnh sạch cuối cùng | 1.351 |
| Tổng annotation COCO | 1.457 |
| Drowning bbox | 711 |
| Swimming bbox | 746 |
| Video nguồn độc lập | 90 |
| Kích thước ảnh phổ biến | 640 × 640 |

Tập sạch được chia theo video thành Development (1.148 ảnh, 66 video; 3-fold CV) và Test khóa (203 ảnh, 24 video). Bộ COCO có 711 bbox Drowning và 746 bbox Swimming; 94,4% ảnh chỉ có một bbox, chỉ 29 ảnh có cả hai lớp, và 15 ảnh có từ ba đối tượng trở lên.

### Quy tắc chống data leakage

1. Frame cùng một `video_id` phải nằm cùng một partition.
2. Test được tách theo video trước khi thực hiện tuning.
3. 645 ảnh không xác minh được video nguồn và 4 ảnh trùng lặp khác nguồn bị loại khỏi tập sạch cuối cùng.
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

- Bộ dữ liệu sạch gồm 1.351/2.000 ảnh từ 90 video; 645 ảnh unresolved và 4 ảnh trùng lặp khác nguồn đã bị loại.
- Số bbox giữa hai lớp gần cân bằng, nhưng 94,4% ảnh chỉ chứa một bbox và chỉ 29 ảnh có đồng thời cả hai lớp; kết quả cảnh đông người vì vậy cần được diễn giải thận trọng.
- Bounding box trung vị chiếm khoảng 7,2% diện tích ảnh, nhưng vẫn có bounding box rất nhỏ.
- Demo xử lý từng khung hình độc lập, chưa theo dõi người qua thời gian hay đánh giá chuỗi hành động.
- Nhãn có thể đảo qua lại giữa `Swimming` và `Drowning` giữa các frame của cùng một video.
- SSD300 có chênh lệch lớn giữa hai lớp trên Test ở Fold 2: Recall Drowning 0.874, còn Recall Swimming 0.288.
- Demo đo trên GTX 1650 Max-Q đạt khoảng 46–90 ms/khung video; tốc độ thực tế phụ thuộc thiết bị và tác vụ xử lý.
- Các lượt chạy dùng một seed (42), ba fold và ngân sách tuning/GPU hữu hạn; Fold 1 vừa tham gia tuning vừa nằm trong CV nên ước lượng Development có thể lạc quan. Nested CV và nhiều seed là hướng cải thiện.
- Tốc độ được đo trên Tesla T4 nhưng kích thước đầu vào và môi trường chạy khác nhau giữa kiến trúc; không xem FPS như benchmark triển khai trực tiếp.
- Demo chỉ đánh giá ngoại tuyến, chưa tích hợp camera thời gian thực và không thay thế nhân viên cứu hộ.
- Dự án phục vụ mục đích học thuật và nghiên cứu; chưa được chứng nhận cho ứng dụng cứu hộ thực tế.

---

## Truy vết thí nghiệm

- W&B Project: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection
- SSD300 experiment log: [experiments/ssd300/ssd300_experiment_log.csv](experiments/ssd300/ssd300_experiment_log.csv)
- RQ2 ablation: [experiments/ablation/rq2_ablation.csv](experiments/ablation/rq2_ablation.csv)
- Giao thức RQ2: [reports/rq2_protocol.md](reports/rq2_protocol.md)
- Audit dữ liệu: [reports/data_audit.md](reports/data_audit.md), [reports/annotion_audit.md](reports/annotion_audit.md), [reports/eda_summary.md](reports/eda_summary.md)

> **Phiên bản số liệu:** các file audit/EDA Markdown trong repository phản ánh giai đoạn COCO trước khi loại 4 ảnh trùng khác nguồn (1.355 ảnh/1.461 bbox). README này dùng số liệu cuối của báo cáo học phần sau khử trùng lặp (1.351 ảnh/1.457 bbox).
