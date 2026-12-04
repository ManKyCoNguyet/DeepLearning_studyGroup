"""P06 - Thực thi RQ2 Ablation Study trên SSD300 (owner: Phương).

Chạy đủ 3 biến thể độc lập (full, no_augmentation, scratch) trên 3 folds Development CV:
    python -m src.experiments.ablation --data-root /kaggle/input/<dataset> --wandb online
Chạy thử nhanh 1 epoch trên máy yếu (chỉ debug):
    python -m src.experiments.ablation --variants full --folds 1 --max-epochs 1 --limit-images 16 --wandb disabled
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.data.collate import collate_fn
from src.data.dataset import DrowningDetectionDataset
from src.data.transforms import build_transforms
from src.evaluation.evaluator import Evaluator
from src.evaluation.metrics import profile_model
from src.evaluation.prediction_adapter import normalize_predictions
from src.models.ssd300 import build_ssd300
from src.training.checkpoint import load_checkpoint, save_best_checkpoint
from src.training.early_stopping import EarlyStopping
from src.training.engine import train_one_epoch, validate_one_epoch
from src.training.wandb_logger import finish_run, init_wandb_run, log_epoch_metrics
from src.tuning.ssd300_tuning import device_info, load_config, make_optimizer
from src.utils.seed import set_seed

VARIANTS = ["full", "no_augmentation", "scratch"]
DEFAULT_FOLDS = [1, 2, 3]
DEFAULT_SEED = 42
CONFIG_DIR = Path("configs/ablation")
OUTPUT_ROOT = Path("experiments/ablation")
SUMMARY_CSV = Path("reports/tables/rq2_ablation.csv")


def make_ablation_loaders(
    data_root: str | Path,
    fold: int,
    batch_size: int,
    image_size: int,
    use_augmentation: bool = True,
    num_workers: int = 2,
    limit_images: int | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[DataLoader, DataLoader]:
    """Tạo train/val DataLoader cho RQ2, bật/tắt augmentation đúng theo biến thể."""
    root = Path(data_root)
    common = dict(
        coco_json=root / "processed/annotations_coco.json",
        image_root=root / "raw/images",
        manifest_csv=root / "splits/video_group_manifest.csv",
        mapping_csv=root / "metadata/video_mapping.csv",
    )
    train_ds = DrowningDetectionDataset(
        split="train",
        fold=fold,
        transforms=build_transforms(train=True, augment=use_augmentation, image_size=image_size),
        **common,
    )
    val_ds = DrowningDetectionDataset(
        split="val",
        fold=fold,
        transforms=build_transforms(train=False, augment=False, image_size=image_size),
        **common,
    )

    if limit_images:
        train_ds = Subset(train_ds, range(min(limit_images, len(train_ds))))
        val_ds = Subset(val_ds, range(min(limit_images, len(val_ds))))

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    return train_loader, val_loader


def _save_val_predictions(predictions: list[dict], path: Path, box_scale: float) -> int:
    records = []
    for p in predictions:
        image_id = int(p["image_id"].reshape(-1)[0])
        one = {"boxes": p["boxes"] * box_scale, "labels": p["labels"], "scores": p["scores"]}
        records += normalize_predictions([one], image_id=image_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records), encoding="utf-8")
    return len(records)


def _train_and_eval_one_fold(
    cfg: dict[str, Any],
    variant: str,
    fold: int,
    variant_dir: Path,
    data_root: str | Path,
    device_str: str,
    num_workers: int,
    wandb_mode: str,
    max_epochs_override: int | None = None,
    limit_images: int | None = None,
) -> dict[str, Any]:
    """Train 1 biến thể ablation trên 1 fold Development và đánh giá checkpoint tốt nhất."""
    seed = int(cfg.get("experiment", {}).get("seed", DEFAULT_SEED))
    set_seed(seed)

    device = torch.device(device_str)
    image_size = int(cfg["model"].get("image_size", 300))
    use_augmentation = bool(cfg.get("data", {}).get("use_augmentation", True))
    tr_cfg = cfg["training"]

    train_loader, val_loader = make_ablation_loaders(
        data_root=data_root,
        fold=fold,
        batch_size=int(tr_cfg["batch_size"]),
        image_size=image_size,
        use_augmentation=use_augmentation,
        num_workers=num_workers,
        limit_images=limit_images,
        seed=seed,
    )

    model = build_ssd300(cfg["model"])
    optimizer = make_optimizer(
        tr_cfg["optimizer"],
        model,
        float(tr_cfg["learning_rate"]),
        float(tr_cfg["weight_decay"]),
    )

    max_epochs = int(max_epochs_override or tr_cfg["epochs"])
    patience = int(tr_cfg["early_stopping"]["patience"])
    monitor = str(tr_cfg["early_stopping"]["monitor"])

    evaluator = Evaluator()
    early = EarlyStopping(patience=patience, mode="max")
    exp_type = f"rq2_{variant}"

    snapshot = {
        "model": "ssd300",
        "phase": "rq2_ablation",
        "variant": variant,
        "pretrained": model.pretrained_info,
        "use_augmentation": use_augmentation,
        "params": tr_cfg,
        "fold": fold,
        "seed": seed,
        "max_epochs": max_epochs,
        "patience": patience,
        "monitor": monitor,
        "image_size": image_size,
        "device": device_info(device),
    }
    run = init_wandb_run(snapshot, "ssd300", exp_type, fold, seed, variant_dir, mode=wandb_mode)

    best_score, best_row, status = None, None, "completed"
    t_start = time.perf_counter()
    try:
        for epoch in range(1, max_epochs + 1):
            t0 = time.perf_counter()
            tr = train_one_epoch(model, train_loader, optimizer, device=device, max_grad_norm=10.0)
            va = validate_one_epoch(model, val_loader, device=device)
            m = evaluator.evaluate(model, val_loader, device=device_str)

            row = {
                "train_loss": tr["train_loss"],
                "val_loss": va["val_loss"],
                "val_map50": m["map_50"],
                "val_map50_95": m["map_50_95"],
                "val_precision": m["precision"],
                "val_recall": m["recall"],
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_time_s": time.perf_counter() - t0,
            }
            log_epoch_metrics(run, epoch, row)
            print(
                f"[{run.name}] epoch {epoch}/{max_epochs}: "
                f"loss {row['train_loss']:.3f}/{row['val_loss']:.3f} "
                f"mAP50 {row['val_map50']:.4f} mAP50-95 {row['val_map50_95']:.4f}"
            )

            score = row[monitor]
            if best_score is None or score > best_score:
                best_score = score
                best_row = {**row, "epoch": epoch}
                save_best_checkpoint(
                    run.out_dir / "best.pt",
                    model,
                    optimizer,
                    epoch=epoch,
                    best_metric=score,
                    config=snapshot,
                    seed=seed,
                    early_stopping_state=early.state_dict(),
                    pretrained_info=model.pretrained_info,
                    experiment_id=run.name,
                )

            if early.step(score):
                status = "early_stopped"
                break
    except Exception as e:
        status = f"failed: {type(e).__name__}: {e}"
        raise
    finally:
        train_time_s = time.perf_counter() - t_start
        summary = {
            "experiment_id": run.name,
            "variant": variant,
            "status": status,
            "fold": fold,
            "seed": seed,
            "pretrained": model.pretrained_info,
            "use_augmentation": use_augmentation,
            "monitor": monitor,
            "best_score": best_score,
            "best_epoch": (best_row or {}).get("epoch"),
            "best_row": best_row,
            "train_time_s": train_time_s,
            "device": device_info(device),
            "wandb_url": run.url,
        }
        (run.out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        finish_run(run, {"best_" + monitor: best_score, "status": status})

    # Đánh giá lại best.pt bằng Evaluator chung + đo latency/FPS
    eval_model = build_ssd300(cfg["model"])
    ckpt = load_checkpoint(run.out_dir / "best.pt", model=eval_model, map_location=device_str)
    eval_model.to(device_str)

    eval_res = Evaluator().evaluate(eval_model, val_loader, device=device_str, return_predictions=True)
    predictions = eval_res.pop("predictions")
    eval_res.pop("ground_truths")

    p, r = eval_res["precision"], eval_res["recall"]
    f1 = (2 * p * r / (p + r)) if (p is not None and r is not None and (p + r) > 0) else None

    sample_image = val_loader.dataset[0][0]
    speed = profile_model(eval_model, sample_image, device=device_str)

    box_scale = eval_model.original_size / image_size
    n_preds = _save_val_predictions(
        predictions, run.out_dir / "predictions" / "predictions.json", box_scale
    )

    metrics = {
        "variant": variant,
        "fold": fold,
        "experiment_id": run.name,
        "status": status,
        "pretrained": str(cfg["model"].get("pretrained")),
        "use_augmentation": use_augmentation,
        "best_epoch": ckpt.get("epoch"),
        "map_50": eval_res["map_50"],
        "map_50_95": eval_res["map_50_95"],
        "map_75": eval_res.get("map_75"),
        "precision": p,
        "recall": r,
        "f1": f1,
        "latency_ms_per_image": speed["latency_ms_per_image"],
        "fps": speed["fps"],
        "num_params": speed["num_params"],
        "train_time_s": train_time_s,
        "num_saved_predictions": n_preds,
        "wandb_url": run.url,
        "checkpoint_path": (run.out_dir / "best.pt").as_posix(),
    }
    (run.out_dir / "eval_best.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    del model, eval_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def run_ablation_variant(
    variant: str,
    folds: list[int] | None = None,
    config_dir: str | Path = CONFIG_DIR,
    output_root: str | Path = OUTPUT_ROOT,
    data_root: str | Path = "data",
    device: str | None = None,
    num_workers: int = 2,
    wandb_mode: str = "offline",
    max_epochs: int | None = None,
    limit_images: int | None = None,
) -> pd.DataFrame:
    """Chạy huấn luyện và đánh giá 3-fold Dev CV cho một biến thể ablation (full / no_augmentation / scratch)."""
    if variant not in VARIANTS:
        raise ValueError(f"Biến thể không hợp lệ: {variant!r}. Phải thuộc {VARIANTS}")

    cfg_path = Path(config_dir) / f"ssd300_{variant}.yaml"
    cfg = load_config(cfg_path)
    target_folds = folds or cfg.get("experiment", {}).get("folds", DEFAULT_FOLDS)
    device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")

    variant_dir = Path(output_root) / variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    for fold in target_folds:
        print(f"\n===== RQ2 Ablation [{variant.upper()}] - Fold {fold} =====")
        m = _train_and_eval_one_fold(
            cfg=cfg,
            variant=variant,
            fold=fold,
            variant_dir=variant_dir,
            data_root=data_root,
            device_str=device_str,
            num_workers=num_workers,
            wandb_mode=wandb_mode,
            max_epochs_override=max_epochs,
            limit_images=limit_images,
        )
        print(
            f"[{variant} | fold {fold}] mAP50={m['map_50']:.4f}  mAP50-95={m['map_50_95']:.4f}  "
            f"P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}"
        )

    # Gom lại từ tất cả eval_best.json trong variant_dir (an toàn khi chạy bù từng fold trên Kaggle)
    latest: dict[int, dict[str, Any]] = {}
    for eval_file in sorted(variant_dir.glob("*/eval_best.json")):
        rec = json.loads(eval_file.read_text(encoding="utf-8"))
        latest[int(rec["fold"])] = rec

    rows = [latest[f] for f in sorted(latest)]
    df_variant = pd.DataFrame(rows)
    df_variant.to_csv(variant_dir / f"ssd300_{variant}_folds.csv", index=False)
    return df_variant


def aggregate_ablation(
    output_root: str | Path = OUTPUT_ROOT,
    summary_csv_path: str | Path = SUMMARY_CSV,
) -> pd.DataFrame:
    """Tổng hợp kết quả 3 biến thể (Mean ± Std trên Dev CV) vào reports/tables/rq2_ablation.csv."""
    root = Path(output_root)
    all_dfs: list[pd.DataFrame] = []

    for v in VARIANTS:
        variant_dir = root / v
        fold_csv = variant_dir / f"ssd300_{v}_folds.csv"
        if fold_csv.exists():
            all_dfs.append(pd.read_csv(fold_csv))
        elif variant_dir.exists():
            recs = [
                json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(variant_dir.glob("*/eval_best.json"))
            ]
            if recs:
                all_dfs.append(pd.DataFrame(recs))

    if not all_dfs:
        raise FileNotFoundError(f"Chưa tìm thấy dữ liệu kết quả ablation nào trong {root}")

    df_all = pd.concat(all_dfs, ignore_index=True)

    metric_cols = [
        "map_50",
        "map_50_95",
        "map_75",
        "precision",
        "recall",
        "f1",
        "latency_ms_per_image",
        "fps",
        "num_params",
        "train_time_s",
    ]

    full_sub = df_all[df_all["variant"] == "full"]
    full_map5095 = float(full_sub["map_50_95"].mean()) if not full_sub.empty else None

    summary_rows: list[dict[str, Any]] = []
    for v in VARIANTS:
        sub = df_all[df_all["variant"] == v]
        if sub.empty:
            continue

        row: dict[str, Any] = {
            "variant": v,
            "pretrained": sub["pretrained"].iloc[0],
            "use_augmentation": bool(sub["use_augmentation"].iloc[0]),
            "num_folds": len(sub),
        }
        for col in metric_cols:
            vals = sub[col].dropna().tolist() if col in sub.columns else []
            if len(vals) >= 1:
                row[f"{col}_mean"] = statistics.mean(vals)
                row[f"{col}_std"] = statistics.stdev(vals) if len(vals) >= 2 else 0.0
            else:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None

        if full_map5095 is not None and row["map_50_95_mean"] is not None:
            row["delta_map_50_95_vs_full"] = row["map_50_95_mean"] - full_map5095
        else:
            row["delta_map_50_95_vs_full"] = None

        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    out_path = Path(summary_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_summary.to_csv(out_path, index=False)

    # Lưu kèm bảng chi tiết từng fold để phục vụ vẽ biểu đồ và viết báo cáo
    df_all.to_csv(out_path.with_name("rq2_ablation_folds.csv"), index=False)
    print("\n===== BẢNG TỔNG HỢP RQ2 ABLATION =====")
    print(
        df_summary[
            ["variant", "pretrained", "use_augmentation", "num_folds",
             "map_50_95_mean", "map_50_95_std", "delta_map_50_95_vs_full",
             "map_50_mean", "f1_mean"]
        ].to_string(index=False)
    )
    print(f"\nĐã xuất: {out_path} và {out_path.with_name('rq2_ablation_folds.csv')}")
    return df_summary


def main() -> None:
    p = argparse.ArgumentParser(description="P06 - RQ2 Ablation Study trên SSD300")
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--folds", type=int, nargs="+", default=DEFAULT_FOLDS)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--wandb", default="offline", choices=["online", "offline", "disabled"])
    p.add_argument("--config-dir", default=str(CONFIG_DIR))
    p.add_argument("--out-dir", default=str(OUTPUT_ROOT))
    p.add_argument("--summary-csv", default=str(SUMMARY_CSV))
    p.add_argument("--max-epochs", type=int, default=None, help="Chỉ dùng khi debug")
    p.add_argument("--limit-images", type=int, default=None, help="Chỉ dùng khi debug")
    p.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Chỉ tổng hợp lại reports/tables/rq2_ablation.csv từ các run đã có",
    )
    args = p.parse_args()

    if not args.aggregate_only:
        for variant in args.variants:
            run_ablation_variant(
                variant=variant,
                folds=args.folds,
                config_dir=args.config_dir,
                output_root=args.out_dir,
                data_root=args.data_root,
                device=args.device,
                num_workers=args.num_workers,
                wandb_mode=args.wandb,
                max_epochs=args.max_epochs,
                limit_images=args.limit_images,
            )

    aggregate_ablation(output_root=args.out_dir, summary_csv_path=args.summary_csv)


if __name__ == "__main__":
    main()
