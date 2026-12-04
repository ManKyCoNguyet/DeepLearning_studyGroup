# ssd300_hpo_f2_s42_20261118-135446

| Mục | Giá trị |
|---|---|
| Experiment ID | `ssd300_hpo_f2_s42_20261118-135446` |
| Tên run (quy ước nhóm) | `TV2_SSD300_HPO-Confirm_Fold2_Seed42` |
| Người chạy | Danh |
| Model | SSD300 |
| Giai đoạn | confirm (experiment_type = hpo) |
| Optuna trial | NA |
| Fold / Seed | 2 / 42 |
| Bắt đầu – kết thúc | 2026-11-18T13:55:39 → 2026-11-18T14:06:08 |
| Thiết bị | Tesla T4 (Google Colab), torch 2.14.1+cu130 |
| Pretrained | torchvision 0.29.1+cu130 SSD300_VGG16_Weights.COCO_V1 |
| Trạng thái | early_stopped |

## Mục đích
Xác nhận 3-fold Development cho trial #2 (cấu hình trong configs/selected/ssd300_best.yaml). Fold 1 cũng là fold dùng để chọn trial nên mean CV hơi lạc quan.

## Lệnh chạy
```bash
python -m src.tuning.ssd300_tuning confirm --num-workers 2 --wandb offline
```
Chạy trên Colab từ thư mục PROJECT; dữ liệu đọc theo `data/splits/video_group_manifest.csv`, chỉ dùng split train/val của Development, **không dùng Test**.

## Cấu hình
- optimizer: SGD
- learning_rate: 0.000684792009557478
- weight_decay: 0.001
- batch_size: 8
- max_epochs: 15, patience: 4, monitor: val_map50_95
- max_train_batches: không giới hạn (cả tập train của fold)
- image_size: 300

## Kết quả (epoch tốt nhất theo monitor)
- best_epoch: 9 / số epoch đã chạy: 13
- val mAP@0.5: 0.6548042361545691
- val mAP@0.5:0.95: 0.32196993069345164
- precision / recall: 0.6530054644808743 / 0.5815085158150851
- tổng thời gian train: 680.7731315410001 s
- epoch cuối: train_loss 1.2772912463122272, val_loss 3.892870303526951
- latency/FPS: chưa đo ở giai đoạn này (đo chung ở bước tổng hợp RQ1 trên cùng thiết bị).

## Lý do dừng
Early stopping: val_map50_95 không tăng sau 4 epoch.

## GPU
Tesla T4 15 GB (Colab). Cột `gpu_mem_mb` trong training_history.csv là `torch.cuda.max_memory_allocated()` không reset giữa các trial (các trial Optuna chạy chung 1 process) nên là đỉnh cộng dồn, không phải bộ nhớ riêng của run này. Không có trial nào bị OOM/FAIL.

## W&B
- URL: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/ls3kzi71 (chạy offline trên Colab, đã sync bằng lệnh bên dưới)
- Thư mục offline: offline-run-20261118_135446-ls3kzi71
- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection experiments/ssd300/hyperparameter_study/confirm/ssd300_hpo_f2_s42_20261118-135446/wandb/offline-run-20261118_135446-ls3kzi71`

## File trong thư mục
- best.pt, config.yaml, metrics_summary.json, run_info.md, summary.json, training_history.csv, wandb
- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; `metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).
