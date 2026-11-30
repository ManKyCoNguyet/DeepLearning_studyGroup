# experiments/ssd300

Người làm: Danh. Kết quả thực nghiệm của mô hình SSD300 (D01–D03).

W&B (project chung của nhóm): https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection
Link từng run có trong `wandb_urls.csv`.

## Các thư mục

- `baseline/`: D01, chạy thử pipeline (1 run).
- `optuna/`: D02, tìm siêu tham số bằng Optuna trên fold 1 (20 trial).
- `hyperparameter_study/`: D02, chạy lại cấu hình tốt nhất trên 3 fold để xác nhận.
- `rq1/`: D03, kết quả chính trên 3 fold.
- `ssd300_experiment_log.csv`: bảng tổng hợp 27 run.
- `colab_d02.ipynb`, `colab_d03.ipynb`: notebook đã dùng để chạy trên Colab.

Mỗi thư mục run có `config.yaml`, `training_history.csv`, `summary.json`, `metrics_summary.json`, `run_info.md`.

## Kết quả chính

- Cấu hình chọn: SGD, lr 6.85e-4, weight decay 1e-3, batch 8 (`configs/selected/ssd300_best.yaml`).
- RQ1 (3 fold): mAP@0.5:0.95 = 0.299 ± 0.023, mAP@0.5 = 0.589 ± 0.058.

## File không có trên GitHub

- `best.pt` (92–273 MB mỗi file, quá giới hạn của GitHub): lưu trên Google Drive của Danh, thư mục `drowning/ssd300_out/` (D01–D02) và `drowning/ssd300_rq1/` (D03).
- `wandb/`: log offline, đã sync lên W&B ở link trên.

