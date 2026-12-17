# ssd300_rq1_f3_s42_20261125-090620

| Mục | Giá trị |
|---|---|
| Experiment ID | `ssd300_rq1_f3_s42_20261125-090620` |
| Tên run (quy ước nhóm) | `TV2_SSD300_RQ1_Fold3_Seed42` |
| Người chạy | Danh |
| Model | SSD300 |
| Giai đoạn | rq1 (experiment_type = rq1) |
| Optuna trial | NA |
| Fold / Seed | 3 / 42 |
| Bắt đầu – kết thúc | 2026-11-25T09:07:12 → 2026-11-25T09:17:34 |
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
- val mAP@0.5: 0.531410536436983
- val mAP@0.5:0.95: 0.27648458844673673
- precision / recall: 0.47584973166368516 / 0.6633416458852868
- tổng thời gian train: 673.1812049229998 s
- epoch cuối: train_loss 1.2982439151320695, val_loss 4.68556776471163
- latency: 20.129173740001534 ms/ảnh, FPS: 49.679137997242194 (batch 1, warmup 20, đo 100 lần trên best.pt bằng profile_model của metrics.py, xem eval_best.json)

## Lý do dừng
Early stopping: val_map50_95 không tăng sau 4 epoch.

## GPU
Tesla T4. Cột `gpu_mem_mb` là `torch.cuda.max_memory_allocated()`, 3 fold chạy chung 1 process nên là đỉnh cộng dồn từ fold đầu đến fold này.

## W&B
- URL: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/ae62mcr4 (chạy offline trên Colab, đã sync bằng lệnh bên dưới)
- Thư mục offline: offline-run-20261125_090620-ae62mcr4
- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection experiments/ssd300/rq1/ssd300_rq1_f3_s42_20261125-090620/wandb/offline-run-20261125_090620-ae62mcr4`

## File trong thư mục
- best.pt, config.yaml, eval_best.json, metrics_summary.json, predictions, run_info.md, summary.json, training_history.csv, wandb
- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; `metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).
