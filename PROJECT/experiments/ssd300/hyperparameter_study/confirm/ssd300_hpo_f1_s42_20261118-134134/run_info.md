# ssd300_hpo_f1_s42_20261118-134134

| Mục | Giá trị |
|---|---|
| Experiment ID | `ssd300_hpo_f1_s42_20261118-134134` |
| Tên run (quy ước nhóm) | `TV2_SSD300_HPO-Confirm_Fold1_Seed42` |
| Người chạy | Danh |
| Model | SSD300 |
| Giai đoạn | confirm (experiment_type = hpo) |
| Optuna trial | NA |
| Fold / Seed | 1 / 42 |
| Bắt đầu – kết thúc | 2026-11-18T13:42:29 → 2026-11-18T13:54:42 |
| Thiết bị | Tesla T4 (Google Colab), torch 2.14.1+cu130 |
| Pretrained | torchvision 0.29.1+cu130 SSD300_VGG16_Weights.COCO_V1 |
| Trạng thái | completed |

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
- best_epoch: 13 / số epoch đã chạy: 15
- val mAP@0.5: 0.5994536766021742
- val mAP@0.5:0.95: 0.3009480796245923
- precision / recall: 0.6351791530944625 / 0.486284289276808
- tổng thời gian train: 785.9523676990002 s
- epoch cuối: train_loss 1.0800432472991444, val_loss 4.128817662325773
- latency/FPS: chưa đo ở giai đoạn này (đo chung ở bước tổng hợp RQ1 trên cùng thiết bị).

## Lý do dừng
Chạy hết số epoch tối đa.

## GPU
Tesla T4 15 GB (Colab). Cột `gpu_mem_mb` trong training_history.csv là `torch.cuda.max_memory_allocated()` không reset giữa các trial (các trial Optuna chạy chung 1 process) nên là đỉnh cộng dồn, không phải bộ nhớ riêng của run này. Không có trial nào bị OOM/FAIL.

## W&B
- URL: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/de6sryjc (chạy offline trên Colab, đã sync bằng lệnh bên dưới)
- Thư mục offline: offline-run-20261118_134135-de6sryjc
- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection experiments/ssd300/hyperparameter_study/confirm/ssd300_hpo_f1_s42_20261118-134134/wandb/offline-run-20261118_134135-de6sryjc`

## File trong thư mục
- best.pt, config.yaml, metrics_summary.json, run_info.md, summary.json, training_history.csv, wandb
- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; `metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).
