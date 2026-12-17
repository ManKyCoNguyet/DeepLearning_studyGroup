# ssd300_hpo_f1_s42_20261118-123219

| Mục | Giá trị |
|---|---|
| Experiment ID | `ssd300_hpo_f1_s42_20261118-123219` |
| Tên run (quy ước nhóm) | `TV2_SSD300_Optuna-T03_Fold1_Seed42` |
| Người chạy | Danh |
| Model | SSD300 |
| Giai đoạn | optuna (experiment_type = hpo) |
| Optuna trial | 3 |
| Fold / Seed | 1 / 42 |
| Bắt đầu – kết thúc | 2026-11-18T12:33:12 → 2026-11-18T12:45:24 |
| Thiết bị | Tesla T4 (Google Colab), torch 2.14.1+cu130 |
| Pretrained | torchvision 0.29.1+cu130 SSD300_VGG16_Weights.COCO_V1 |
| Trạng thái | completed |

## Mục đích
Optuna trial #3 (TPE + MedianPruner, chỉ fold 1).

## Lệnh chạy
```bash
python -m src.tuning.ssd300_tuning optuna --num-workers 2 --wandb offline
```
Chạy trên Colab từ thư mục PROJECT; dữ liệu đọc theo `data/splits/video_group_manifest.csv`, chỉ dùng split train/val của Development, **không dùng Test**.

## Cấu hình
- optimizer: SGD
- learning_rate: 0.0006647135865318024
- weight_decay: 0.001
- batch_size: 8
- max_epochs: 15, patience: 4, monitor: val_map50_95
- max_train_batches: không giới hạn (cả tập train của fold)
- image_size: 300

## Kết quả (epoch tốt nhất theo monitor)
- best_epoch: 13 / số epoch đã chạy: 15
- val mAP@0.5: 0.5873495949956815
- val mAP@0.5:0.95: 0.29414325619242115
- precision / recall: 0.635483870967742 / 0.4912718204488778
- tổng thời gian train: 783.6225689560001 s
- epoch cuối: train_loss 1.082190716407246, val_loss 4.181743530174354
- latency/FPS: chưa đo ở giai đoạn này (đo chung ở bước tổng hợp RQ1 trên cùng thiết bị).

## Lý do dừng
Chạy hết số epoch tối đa.

## GPU
Tesla T4 15 GB (Colab). Cột `gpu_mem_mb` trong training_history.csv là `torch.cuda.max_memory_allocated()` không reset giữa các trial (các trial Optuna chạy chung 1 process) nên là đỉnh cộng dồn, không phải bộ nhớ riêng của run này. Không có trial nào bị OOM/FAIL.

## W&B
- URL: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/xexzcz39 (chạy offline trên Colab, đã sync bằng lệnh bên dưới)
- Thư mục offline: offline-run-20261118_123219-xexzcz39
- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection experiments/ssd300/optuna/ssd300_hpo_f1_s42_20261118-123219/wandb/offline-run-20261118_123219-xexzcz39`

## File trong thư mục
- best.pt, config.yaml, metrics_summary.json, run_info.md, summary.json, training_history.csv, wandb
- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; `metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).
