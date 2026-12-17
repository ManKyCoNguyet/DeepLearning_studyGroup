# ssd300/hyperparameter_study

Người làm: Danh (D02).

Lấy cấu hình tốt nhất từ Optuna (trial 2) chạy lại trên 3 fold để kiểm tra cấu hình không chỉ tốt ở fold 1.

| Fold | val mAP@0.5:0.95 | W&B |
|---|---|---|
| 1 | 0.301 | https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/de6sryjc |
| 2 | 0.322 | https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/ls3kzi71 |
| 3 | 0.266 | https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/t0p5skpq |
| Trung bình | 0.296 ± 0.028 | |

Kết quả ổn định nên cấu hình này được lưu vào `configs/selected/ssd300_best.yaml` và dùng cho RQ1.

File:
- `confirm_3fold.csv`: kết quả 3 fold.
- `ssd300_screening.csv`: val mAP trung bình theo từng giá trị tham số.
- `confirm/`: 3 thư mục run.

`best.pt` (182 MB mỗi file) không có trên GitHub, lưu trên Google Drive của Danh: `drowning/ssd300_out/`.

Lệnh chạy: `python -m src.tuning.ssd300_tuning confirm --wandb offline`
