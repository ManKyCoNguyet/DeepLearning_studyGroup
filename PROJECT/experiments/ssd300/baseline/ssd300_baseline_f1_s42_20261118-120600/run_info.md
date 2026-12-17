# ssd300_baseline_f1_s42_20261118-120600

| Mục | Giá trị |
|---|---|
| Experiment ID | `ssd300_baseline_f1_s42_20261118-120600` |
| Tên run (quy ước nhóm) | `TV2_SSD300_Baseline_Fold1_Seed42` |
| Người chạy | Danh |
| Model | SSD300 |
| Giai đoạn | baseline (experiment_type = baseline) |
| Optuna trial | NA |
| Fold / Seed | 1 / 42 |
| Bắt đầu – kết thúc | 2026-11-18T12:06:44 → 2026-11-18T12:08:04 |
| Thiết bị | Tesla T4 (Google Colab), torch 2.14.1+cu130 |
| Pretrained | torchvision 0.29.1+cu130 SSD300_VGG16_Weights.COCO_V1 |
| Trạng thái | completed |

## Mục đích
Fast smoke baseline (pretrained COCO, tối đa 3 epochs x 30 batches) để kiểm tra pipeline; không dùng để xếp hạng mô hình.

## Lệnh chạy
```bash
python -m src.tuning.ssd300_tuning baseline --num-workers 2 --wandb offline
```
Chạy trên Colab từ thư mục PROJECT; dữ liệu đọc theo `data/splits/video_group_manifest.csv`, chỉ dùng split train/val của Development, **không dùng Test**.

## Cấu hình
- optimizer: AdamW
- learning_rate: 0.0001
- weight_decay: 0.0001
- batch_size: 16
- max_epochs: 3, patience: 2, monitor: val_map50
- max_train_batches: 30
- image_size: 300

## Kết quả (epoch tốt nhất theo monitor)
- best_epoch: 3 / số epoch đã chạy: 3
- val mAP@0.5: 0.40962756185637955
- val mAP@0.5:0.95: 0.198507880015874
- precision / recall: 0.6206896551724138 / 0.26932668329177056
- tổng thời gian train: 121.48551215300006 s
- epoch cuối: train_loss 3.2611833413441977, val_loss 4.057745458553364
- latency/FPS: chưa đo ở giai đoạn này (đo chung ở bước tổng hợp RQ1 trên cùng thiết bị).

## Lý do dừng
Chạy hết số epoch tối đa.

## GPU
Tesla T4 15 GB (Colab). Cột `gpu_mem_mb` trong training_history.csv là `torch.cuda.max_memory_allocated()` không reset giữa các trial (các trial Optuna chạy chung 1 process) nên là đỉnh cộng dồn, không phải bộ nhớ riêng của run này. Không có trial nào bị OOM/FAIL.

## W&B
- URL: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/j3i6gpcq (chạy offline trên Colab, đã sync bằng lệnh bên dưới)
- Thư mục offline: offline-run-20261118_120602-j3i6gpcq
- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection experiments/ssd300/baseline/ssd300_baseline_f1_s42_20261118-120600/wandb/offline-run-20261118_120602-j3i6gpcq`

## File trong thư mục
- best.pt, config.yaml, metrics_summary.json, run_info.md, summary.json, training_history.csv, wandb
- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; `metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).
