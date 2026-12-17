"""D03 - Chạy SSD300 3-fold cho RQ1 (người viết: Danh).

Dùng cấu hình đã chốt ở D02 (configs/selected/ssd300_best.yaml), chạy đủ 3 fold của
Development theo manifest chung, không dùng Test.

Mỗi fold tạo 1 thư mục experiments/ssd300/rq1/ssd300_rq1_f<fold>_s42_<thời gian>/ gồm:
    config.yaml, training_history.csv, summary.json, best.pt   (giống các run D02)
    eval_best.json            : đánh giá lại best.pt bằng evaluator chung (mAP, P/R) + profile_model
                                (latency, FPS, số tham số) của metrics.py
    predictions/predictions.json : dự đoán của best.pt trên tập val dạng COCO-results
                                (image_id, category_id, bbox xywh theo ảnh gốc 640, score) cho phân tích lỗi
Sau 3 fold ghi thêm experiments/ssd300/rq1/ssd300_rq1_3fold.csv (từng fold + mean ± std).

Chạy từ thư mục PROJECT:
    python -m src.tuning.ssd300_rq1 --num-workers 2 --wandb offline
Thử nhanh trên máy yếu (không dùng làm kết quả):
    python -m src.tuning.ssd300_rq1 --device cpu --max-epochs 1 --limit-images 16 --wandb disabled --out-dir experiments/ssd300/rq1_debug
"""
import argparse
import json
import statistics
from pathlib import Path

import pandas as pd
import torch

from src.evaluation.evaluator import Evaluator
from src.evaluation.metrics import profile_model
from src.evaluation.prediction_adapter import normalize_predictions
from src.models.ssd300 import build_ssd300
from src.training.checkpoint import load_checkpoint
from src.tuning.ssd300_tuning import BEST_CONFIG, load_config, make_loaders, train_and_validate
from src.utils.seed import set_seed

FOLDS = [1, 2, 3]
SEED = 42
OUT_DIR = Path("experiments/ssd300/rq1")

# các cột đưa vào bảng tổng hợp 3 fold (đọc từ eval_best.json, tên key theo evaluator/metrics của Tiến)
METRICS = ["map_50", "map_50_95", "map_75", "precision", "recall", "f1",
           "latency_ms_per_image", "fps", "num_params", "train_time_s"]


def save_val_predictions(predictions, path, box_scale):
    """Ghi dự đoán ra predictions.json dạng COCO-results, box nhân về ảnh gốc để khớp annotations_coco.json."""
    records = []
    for p in predictions:
        image_id = int(p["image_id"].reshape(-1)[0])
        one = {"boxes": p["boxes"] * box_scale, "labels": p["labels"], "scores": p["scores"]}
        records += normalize_predictions([one], image_id=image_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records), encoding="utf-8")
    return len(records)


def eval_best_checkpoint(cfg, args, fold, run_dir, train_time_s):
    """Nạp best.pt của fold rồi đánh giá lại trên tập val bằng evaluator chung, đo thêm latency."""
    model = build_ssd300(cfg["model"])
    ckpt = load_checkpoint(run_dir / "best.pt", model=model, map_location=args.device)
    model.to(args.device)

    _, val_loader = make_loaders(args, fold, cfg["training"]["batch_size"], args.image_size, seed=SEED)
    result = Evaluator().evaluate(model, val_loader, device=args.device, return_predictions=True)
    predictions = result.pop("predictions")
    result.pop("ground_truths")

    # F1 evaluator mới không trả, tự tính từ P/R cho bảng RQ1
    p, r = result["precision"], result["recall"]
    result["f1"] = 2 * p * r / (p + r) if p is not None and r is not None and p + r > 0 else None

    # latency / FPS / số tham số: batch 1, warmup 20, đo 100 lần (theo metrics.py của Tiến)
    sample_image = val_loader.dataset[0][0]
    speed = profile_model(model, sample_image, device=args.device)

    metrics = {"experiment_id": run_dir.name, "model": "ssd300", "experiment_type": "rq1",
               "fold": fold, "seed": SEED, "best_epoch": ckpt.get("epoch"),
               "checkpoint_path": (run_dir / "best.pt").as_posix(),
               "train_time_s": train_time_s, **result, **speed}

    box_scale = model.original_size / args.image_size      # 640 / 300
    n = save_val_predictions(predictions, run_dir / "predictions" / "predictions.json", box_scale)
    metrics["num_saved_predictions"] = n
    (run_dir / "eval_best.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str),
                                            encoding="utf-8")
    return metrics


def main():
    p = argparse.ArgumentParser(description="D03 - SSD300 3-fold RQ1")
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--image-size", type=int, default=300)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--wandb", default="offline", choices=["online", "offline", "disabled"])
    p.add_argument("--folds", type=int, nargs="+", default=FOLDS, help="mặc định chạy cả 3 fold")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--max-epochs", type=int, default=None, help="chỉ để debug, ghi đè số epoch")
    p.add_argument("--limit-images", type=int, default=None, help="chỉ để debug, cắt bớt ảnh")
    args = p.parse_args()

    cfg = load_config(BEST_CONFIG)
    tr = cfg["training"]
    params = {"optimizer": tr["optimizer"], "learning_rate": tr["learning_rate"],
              "weight_decay": tr["weight_decay"], "batch_size": tr["batch_size"]}
    print("Cấu hình RQ1 (từ", BEST_CONFIG + "):", params)
    out_dir = Path(args.out_dir)

    rows = []
    for fold in args.folds:
        print(f"\n===== Fold {fold} =====")
        set_seed(SEED)
        model = build_ssd300(cfg["model"])
        try:
            r = train_and_validate(model, params, args, fold=fold,
                                   max_epochs=args.max_epochs or tr["epochs"],
                                   patience=tr["early_stopping"]["patience"],
                                   monitor=tr["early_stopping"]["monitor"],
                                   experiment_type="rq1", out_dir=out_dir, seed=SEED)
        except Exception as e:
            # lỗi đã được ghi vào summary.json của run; ghi thêm 1 dòng rồi chạy tiếp fold sau
            print(f"Fold {fold} lỗi: {e}")
            rows.append({"fold": fold, "status": f"failed: {e}"})
            continue

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        run_dir = out_dir / r["experiment_id"]
        m = eval_best_checkpoint(cfg, args, fold, run_dir, r["train_time_s"])
        print(f"Fold {fold}: mAP50 {m['map_50']:.4f}  mAP50-95 {m['map_50_95']:.4f}  "
              f"P {m['precision']}  R {m['recall']}  {m['latency_ms_per_image']:.1f} ms/ảnh")

    # Bảng tổng hợp đọc lại từ mọi eval_best.json trong out_dir, để nếu Colab bị ngắt
    # và chạy bù 1 fold (--folds 3) thì bảng vẫn đủ 3 fold. Fold chạy nhiều lần thì lấy run mới nhất.
    latest = {}
    for eval_file in sorted(out_dir.glob("ssd300_rq1_f*/eval_best.json")):
        m = json.loads(eval_file.read_text(encoding="utf-8"))
        summary = json.loads((eval_file.parent / "summary.json").read_text(encoding="utf-8"))
        row = {"fold": m["fold"], "experiment_id": m["experiment_id"], "status": summary["status"],
               "best_epoch": m["best_epoch"]}
        for k in METRICS:
            row[k] = m.get(k)
        row["wandb_url"] = summary.get("wandb_url")
        row["checkpoint_path"] = m["checkpoint_path"]
        latest[m["fold"]] = row          # tên thư mục có thời gian nên run sau ghi đè run trước
    failed = [r for r in rows if r["fold"] not in latest]
    rows = [latest[f] for f in sorted(latest)] + failed

    # thêm 2 dòng mean và std ở cuối bảng
    ok = [r for r in rows if r.get("map_50_95") is not None]
    if len(ok) >= 2:
        mean_row = {"fold": "mean"}
        std_row = {"fold": "std"}
        for k in METRICS:
            values = [r[k] for r in ok if r.get(k) is not None]
            if len(values) >= 2:
                mean_row[k] = statistics.mean(values)
                std_row[k] = statistics.stdev(values)
        rows += [mean_row, std_row]
        print(f"\nSSD300 RQ1 ({len(ok)} fold): mAP50-95 = {mean_row['map_50_95']:.4f} ± {std_row['map_50_95']:.4f}, "
              f"mAP50 = {mean_row['map_50']:.4f} ± {std_row['map_50']:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / "ssd300_rq1_3fold.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    print("Đã ghi", table)
    print("Bước tiếp theo: python -m src.tuning.ssd300_run_logs  (sinh metrics_summary.json, run_info.md)")


if __name__ == "__main__":
    main()
