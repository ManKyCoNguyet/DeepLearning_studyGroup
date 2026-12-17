# ssd300_hpo_f1_s42_20261118-121910

| Mục | Giá trị |
|---|---|
| Experiment ID | `ssd300_hpo_f1_s42_20261118-121910` |
| Tên run (quy ước nhóm) | `TV2_SSD300_Optuna-T02_Fold1_Seed42` |
| Người chạy | Danh |
| Model | SSD300 |
| Giai đoạn | optuna (experiment_type = hpo) |
| Optuna trial | 2 |
| Fold / Seed | 1 / 42 |
| Bắt đầu – kết thúc | 2026-11-18T12:20:03 → 2026-11-18T12:32:15 |
| Thiết bị | Tesla T4 (Google Colab), torch 2.14.1+cu130 |
| Pretrained | torchvision 0.29.1+cu130 SSD300_VGG16_Weights.COCO_V1 |
| Trạng thái | completed |

## Mục đích
Optuna trial #2 (TPE + MedianPruner, chỉ fold 1). Đây là trial tốt nhất, được chọn để xác nhận 3-fold.

## Lệnh chạy
```bash
python -m src.tuning.ssd300_tuning optuna --num-workers 2 --wandb offline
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
- best_epoch: 13 / số epoch đã chạy: 15
- val mAP@0.5: 0.5966733631519905
- val mAP@0.5:0.95: 0.30171420810608557
- precision / recall: 0.637223974763407 / 0.5037406483790524
- tổng thời gian train: 784.1778031210001 s
- epoch cuối: train_loss 1.0669678191838696, val_loss 4.1945439029049565
- latency/FPS: chưa đo ở giai đoạn này (đo chung ở bước tổng hợp RQ1 trên cùng thiết bị).

## Lý do dừng
Chạy hết số epoch tối đa.

## GPU
Tesla T4 15 GB (Colab). Cột `gpu_mem_mb` trong training_history.csv là `torch.cuda.max_memory_allocated()` không reset giữa các trial (các trial Optuna chạy chung 1 process) nên là đỉnh cộng dồn, không phải bộ nhớ riêng của run này. Không có trial nào bị OOM/FAIL.

## W&B
- URL: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/j7v4dqae (chạy offline trên Colab, đã sync bằng lệnh bên dưới)
- Thư mục offline: offline-run-20261118_121910-j7v4dqae
- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection experiments/ssd300/optuna/ssd300_hpo_f1_s42_20261118-121910/wandb/offline-run-20261118_121910-j7v4dqae`

## File trong thư mục
- best.pt, config.yaml, metrics_summary.json, run_info.md, summary.json, training_history.csv, wandb
- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; `metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).
