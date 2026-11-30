# ssd300_rq1_f2_s42_20261125-085445

| Mục | Giá trị |
|---|---|
| Experiment ID | `ssd300_rq1_f2_s42_20261125-085445` |
| Tên run (quy ước nhóm) | `TV2_SSD300_RQ1_Fold2_Seed42` |
| Người chạy | Danh |
| Model | SSD300 |
| Giai đoạn | rq1 (experiment_type = rq1) |
| Optuna trial | NA |
| Fold / Seed | 2 / 42 |
| Bắt đầu – kết thúc | 2026-11-25T08:55:37 → 2026-11-25T09:05:56 |
| Thiết bị | Tesla T4 (Google Colab), torch 2.14.1+cu130 |
| Pretrained | torchvision 0.29.1+cu130 SSD300_VGG16_Weights.COCO_V1 |
| Trạng thái | early_stopped |

## Mục đích
RQ1 3-fold Development.

## Lệnh chạy
```bash
python -m src.tuning.ssd300_rq1 --num-workers 2 --wandb offline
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
- val mAP@0.5: 0.6474327823504076
- val mAP@0.5:0.95: 0.3227932719084934
- precision / recall: 0.5356489945155393 / 0.7128953771289538
- tổng thời gian train: 670.2857156499999 s
- epoch cuối: train_loss 1.2710151806026893, val_loss 3.9109754787655326
- latency: 20.391389760002312 ms/ảnh, FPS: 49.040306314064914 (batch 1, warmup 20, đo 100 lần trên best.pt bằng profile_model của metrics.py, xem eval_best.json)

## Lý do dừng
Early stopping: val_map50_95 không tăng sau 4 epoch.

## GPU
Tesla T4. Cột `gpu_mem_mb` là `torch.cuda.max_memory_allocated()`, 3 fold chạy chung 1 process nên là đỉnh cộng dồn từ fold đầu đến fold này.

## W&B
- URL: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/pd5o03qp (chạy offline trên Colab, đã sync bằng lệnh bên dưới)
- Thư mục offline: offline-run-20261125_085445-pd5o03qp
- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection experiments/ssd300/rq1/ssd300_rq1_f2_s42_20261125-085445/wandb/offline-run-20261125_085445-pd5o03qp`

## File trong thư mục
- best.pt, config.yaml, eval_best.json, metrics_summary.json, predictions, run_info.md, summary.json, training_history.csv, wandb
- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; `metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).
