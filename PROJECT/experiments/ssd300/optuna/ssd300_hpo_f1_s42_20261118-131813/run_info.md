# ssd300_hpo_f1_s42_20261118-131813

| Mục | Giá trị |
|---|---|
| Experiment ID | `ssd300_hpo_f1_s42_20261118-131813` |
| Tên run (quy ước nhóm) | `TV2_SSD300_Optuna-T12_Fold1_Seed42` |
| Người chạy | Danh |
| Model | SSD300 |
| Giai đoạn | optuna (experiment_type = hpo) |
| Optuna trial | 12 |
| Fold / Seed | 1 / 42 |
| Bắt đầu – kết thúc | 2026-11-18T13:18:59 → 2026-11-18T13:20:29 |
| Thiết bị | Tesla T4 (Google Colab), torch 2.14.1+cu130 |
| Pretrained | torchvision 0.29.1+cu130 SSD300_VGG16_Weights.COCO_V1 |
| Trạng thái | pruned |

## Mục đích
Optuna trial #12 (TPE + MedianPruner, chỉ fold 1). Bị MedianPruner dừng sau epoch 3; giá trị lúc prune = 0.1303.

## Lệnh chạy
```bash
python -m src.tuning.ssd300_tuning optuna --num-workers 2 --wandb offline
```
Chạy trên Colab từ thư mục PROJECT; dữ liệu đọc theo `data/splits/video_group_manifest.csv`, chỉ dùng split train/val của Development, **không dùng Test**.

## Cấu hình
- optimizer: SGD
- learning_rate: 0.0007416160366854685
- weight_decay: 0.001
- batch_size: 32
- max_epochs: 15, patience: 4, monitor: val_map50_95
- max_train_batches: không giới hạn (cả tập train của fold)
- image_size: 300

## Kết quả (epoch tốt nhất theo monitor)
- best_epoch: 3 / số epoch đã chạy: 3
- val mAP@0.5: 0.27667620409141097
- val mAP@0.5:0.95: 0.1303309829158043
- precision / recall: 0.4090909090909091 / 0.04488778054862843
- tổng thời gian train: 135.83360453899968 s
- epoch cuối: train_loss 3.8629435958587326, val_loss 4.019544215016551
- latency/FPS: chưa đo ở giai đoạn này (đo chung ở bước tổng hợp RQ1 trên cùng thiết bị).

## Lý do dừng
MedianPruner của Optuna dừng trial sau epoch 3 vì kém median các trial trước.

## GPU
Tesla T4 15 GB (Colab). Cột `gpu_mem_mb` trong training_history.csv là `torch.cuda.max_memory_allocated()` không reset giữa các trial (các trial Optuna chạy chung 1 process) nên là đỉnh cộng dồn, không phải bộ nhớ riêng của run này. Không có trial nào bị OOM/FAIL.

## W&B
- URL: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/4qdx23uq (chạy offline trên Colab, đã sync bằng lệnh bên dưới)
- Thư mục offline: offline-run-20261118_131813-4qdx23uq
- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection experiments/ssd300/optuna/ssd300_hpo_f1_s42_20261118-131813/wandb/offline-run-20261118_131813-4qdx23uq`

## File trong thư mục
- best.pt, config.yaml, metrics_summary.json, run_info.md, summary.json, training_history.csv, wandb
- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; `metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).
