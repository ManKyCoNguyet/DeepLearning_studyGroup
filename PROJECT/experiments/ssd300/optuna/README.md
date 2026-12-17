# ssd300/optuna

Người làm: Danh (D02).

Tìm siêu tham số cho SSD300 bằng Optuna trên fold 1, chạy 20 trial. Tìm trong: optimizer (SGD, AdamW), learning rate, weight decay, batch size.

- Trial tốt nhất: trial 2, val mAP@0.5:0.95 = 0.3017 (SGD, lr 6.85e-4, weight decay 1e-3, batch 8).
- W&B trial tốt nhất: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/j7v4dqae
- Link W&B của cả 20 trial: `../wandb_urls.csv`.

File:
- `trials.csv`: kết quả 20 trial.
- `ssd300_study.db`: file lưu study của Optuna.
- Mỗi thư mục `ssd300_hpo_f1_s42_...` là 1 trial.

`best.pt` của các trial (92 MB mỗi file) không có trên GitHub, lưu trên Google Drive của Danh: `drowning/ssd300_out/`.

Lệnh chạy: `python -m src.tuning.ssd300_tuning optuna --wandb offline`
