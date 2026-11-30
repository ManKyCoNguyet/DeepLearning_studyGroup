# ssd300_rq1_f1_s42_20261125-084120

| Mục | Giá trị |
|---|---|
| Experiment ID | `ssd300_rq1_f1_s42_20261125-084120` |
| Tên run (quy ước nhóm) | `TV2_SSD300_RQ1_Fold1_Seed42` |
| Người chạy | Danh |
| Model | SSD300 |
| Giai đoạn | rq1 (experiment_type = rq1) |
| Optuna trial | NA |
| Fold / Seed | 1 / 42 |
| Bắt đầu – kết thúc | 2026-11-25T08:42:18 → 2026-11-25T08:54:22 |
| Thiết bị | Tesla T4 (Google Colab), torch 2.14.1+cu130 |
| Pretrained | torchvision 0.29.1+cu130 SSD300_VGG16_Weights.COCO_V1 |
| Trạng thái | completed |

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
- best_epoch: 12 / số epoch đã chạy: 15
- val mAP@0.5: 0.587679234392863
- val mAP@0.5:0.95: 0.29898097952063063
- precision / recall: 0.5489749430523918 / 0.600997506234414
- tổng thời gian train: 778.048932203 s
- epoch cuối: train_loss 1.0738270004642432, val_loss 4.110858302921444
- latency: 20.2404727000021 ms/ảnh, FPS: 49.405960760980456 (batch 1, warmup 20, đo 100 lần trên best.pt bằng profile_model của metrics.py, xem eval_best.json)

## Lý do dừng
Chạy hết số epoch tối đa.

## GPU
Tesla T4. Cột `gpu_mem_mb` là `torch.cuda.max_memory_allocated()`, 3 fold chạy chung 1 process nên là đỉnh cộng dồn từ fold đầu đến fold này.

## W&B
- URL: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/ge9oujta (chạy offline trên Colab, đã sync bằng lệnh bên dưới)
- Thư mục offline: offline-run-20261125_084122-ge9oujta
- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection experiments/ssd300/rq1/ssd300_rq1_f1_s42_20261125-084120/wandb/offline-run-20261125_084122-ge9oujta`

## File trong thư mục
- best.pt, config.yaml, eval_best.json, metrics_summary.json, predictions, run_info.md, summary.json, training_history.csv, wandb
- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; `metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).
