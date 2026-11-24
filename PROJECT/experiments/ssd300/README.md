# SSD300 experiments
Danh phụ trách model baseline. Tuân thủ experiment contract chung.

## Chạy D02 trên Kaggle (GPU, bật Internet)
```bash
cd /kaggle/working/PROJECT
pip install -q pycocotools optuna
python -m src.tuning.ssd300_tuning baseline --data-root /kaggle/input/<dataset>/data
python -m src.tuning.ssd300_tuning optuna   --data-root /kaggle/input/<dataset>/data
python -m src.tuning.ssd300_tuning confirm  --data-root /kaggle/input/<dataset>/data
```
- `--data-root` là thư mục có `processed/`, `raw/`, `splits/`, `metadata/`.
- Thêm `--wandb online` nếu đã đặt `WANDB_API_KEY`; mặc định ghi offline.
- Optuna lưu ở `optuna/ssd300_study.db`, bị ngắt thì chạy lại lệnh là chạy tiếp.
- Xong thì tải về: `experiments/ssd300/`, `reports/tables/hyperparameter_study/`,
  `reports/figures/hyperparameter_study/ssd300/`, `configs/selected/ssd300_best.yaml`.
