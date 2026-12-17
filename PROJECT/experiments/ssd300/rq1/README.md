# ssd300/rq1

Người làm: Danh (D03).

Kết quả SSD300 cho RQ1: train và đánh giá trên 3 fold của Development với cấu hình `configs/selected/ssd300_best.yaml`. Không dùng tập Test.

| Fold | mAP@0.5:0.95 | mAP@0.5 | Precision | Recall | W&B |
|---|---|---|---|---|---|
| 1 | 0.299 | 0.588 | 0.549 | 0.601 | https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/ge9oujta |
| 2 | 0.323 | 0.647 | 0.536 | 0.713 | https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/pd5o03qp |
| 3 | 0.277 | 0.531 | 0.476 | 0.663 | https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/ae62mcr4 |
| Trung bình | 0.299 ± 0.023 | 0.589 ± 0.058 | 0.520 | 0.659 | |

Tốc độ: khoảng 20 ms/ảnh trên GPU Tesla T4.

File:
- `ssd300_rq1_3fold.csv`: bảng kết quả 3 fold.
- `error_analysis/`: bảng phân tích lỗi theo fold và theo video cho mục 4.5.1, sinh bởi `python -m src.tuning.ssd300_error_analysis`.
- Mỗi thư mục run có thêm `eval_best.json` (đánh giá lại `best.pt`) và `predictions/predictions.json` (dự đoán trên tập val).

`best.pt` (182 MB mỗi file) không có trên GitHub, lưu trên Google Drive của Danh: `drowning/ssd300_rq1/`. File của fold 2 được dùng cho demo.


