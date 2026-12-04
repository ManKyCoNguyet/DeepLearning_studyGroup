from __future__ import annotations

import copy
import csv
import gc
import inspect
import json
import math
import os
import random
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
import optuna
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.collate import collate_fn
from src.data.dataset import DrowningDetectionDataset
from src.data.transforms import build_transforms
from src.evaluation.evaluator import Evaluator
from src.evaluation.metrics import count_parameters, measure_latency
from src.training.checkpoint import save_checkpoint
from src.training.early_stopping import EarlyStopping
from src.training.engine import train_one_epoch, validate_one_epoch
from src.training.history import HISTORY_COLUMNS, export_history_csv
from src.training.wandb_logger import init_wandb_run, log_artifact, log_epoch_metrics


def _call_compat(fn: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(**kwargs)
    return fn(**{k: v for k, v in kwargs.items() if k in sig.parameters})


def sanitize_for_yaml(obj: Any) -> Any:
    """Chuyển numpy/Tensor/Path sang kiểu Python thuần để dump YAML/JSON an toàn."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return "NA" if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return sanitize_for_yaml(obj.item())
    if isinstance(obj, np.ndarray):
        return [sanitize_for_yaml(x) for x in obj.tolist()]
    if torch.is_tensor(obj):
        return sanitize_for_yaml(obj.detach().cpu().item() if obj.numel() == 1 else obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_for_yaml(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_yaml(v) for v in obj]
    return str(obj)


def is_missing_metric(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip().upper() in ("", "NA", "NAN", "NONE", "NULL")
    try:
        return math.isnan(float(val)) or math.isinf(float(val))
    except (TypeError, ValueError):
        return True


def format_metric_or_na(val: Any, digits: int = 6) -> Any:
    return "NA" if is_missing_metric(val) else round(float(val), digits)


def format_experiment_id(
    *,
    model_name: str,
    exp_tag: str,
    fold: int,
    seed: int,
    common_cfg: Optional[Dict[str, Any]] = None,
    base_model_cfg: Optional[Dict[str, Any]] = None,
) -> str:
    """Đặt tên run thống nhất: <model>_<tag>_fold<k>_seed<s>."""
    return f"{model_name.strip().lower()}_{exp_tag}_fold{int(fold)}_seed{int(seed)}"


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_optimizer_builder(
    model: torch.nn.Module,
    params: Dict[str, Any],
    model_cfg: Optional[Dict[str, Any]] = None,
) -> torch.optim.Optimizer:
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt_name = str(params.get("optimizer", "SGD")).strip().upper()
    lr = float(params.get("learning_rate", params.get("lr", 0.001)))
    wd = float(params.get("weight_decay", 0.0005))
    momentum = float(((model_cfg or {}).get("train") or {}).get("momentum", 0.9))
    if opt_name == "SGD":
        return torch.optim.SGD(trainable, lr=lr, momentum=momentum, weight_decay=wd)
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)


class _MaxBatchesDataLoader:
    def __init__(self, dataloader: DataLoader, max_batches: int) -> None:
        self.dataloader = dataloader
        self.max_batches = max(1, int(max_batches))

    def __iter__(self) -> Iterable:
        for idx, batch in enumerate(self.dataloader):
            if idx >= self.max_batches:
                break
            yield batch

    def __len__(self) -> int:
        return min(len(self.dataloader), self.max_batches)


def _create_transform(split: str, image_size: int, augment: bool, normalize: bool) -> Any:
    is_train = split == "train"
    candidates = {
        "split": split,
        "is_train": is_train,
        "train": is_train,
        "image_size": int(image_size),
        "img_size": int(image_size),
        "size": int(image_size),
        "augment": bool(augment),
        "normalize": bool(normalize),
    }
    accepted = inspect.signature(build_transforms).parameters
    kwargs = {k: v for k, v in candidates.items() if k in accepted}
    return build_transforms(**kwargs)


def build_dev_dataloaders(
    common_cfg: Dict[str, Any],
    fold: int,
    batch_size: int,
    image_size: int,
    internal_normalize: bool,
    label_offset: int = 0,
    augment_train: bool = True,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    if int(fold) not in (1, 2, 3):
        raise ValueError(f"Development fold phải thuộc {{1, 2, 3}}, nhận {fold!r}.")

    norm = not bool(internal_normalize)
    train_tf = _create_transform("train", image_size=image_size, augment=augment_train, normalize=norm)
    val_tf = _create_transform("val", image_size=image_size, augment=False, normalize=norm)

    data_sec = common_cfg.get("data", {})
    manifest_path = data_sec.get("manifest_path", "data/splits/video_group_manifest.csv")
    annotations_path = data_sec.get("annotations_path", "data/processed/annotations_coco.json")
    image_root = data_sec.get("image_root", "data/raw/images")

    def _make_ds(split_name: str, tf: Any) -> DrowningDetectionDataset:
        ds_candidates = {
            "manifest_csv": manifest_path,
            "manifest_path": manifest_path,
            "coco_json": annotations_path,
            "annotations_json": annotations_path,
            "annotations_path": annotations_path,
            "image_root": image_root,
            "images_dir": image_root,
            "split": split_name,
            "fold": int(fold),
            "transforms": tf,
            "transform": tf,
            "label_offset": int(label_offset),
        }
        accepted = inspect.signature(DrowningDetectionDataset.__init__).parameters
        return DrowningDetectionDataset(**{k: v for k, v in ds_candidates.items() if k in accepted})

    train_ds = _make_ds("train", train_tf)
    val_ds = _make_ds("val", val_tf)

    use_pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True, num_workers=num_workers, pin_memory=use_pin, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=int(batch_size), shuffle=False, num_workers=num_workers, pin_memory=use_pin, collate_fn=collate_fn)
    return train_loader, val_loader


def write_csv_rows(csv_path: Path, rows: List[Dict[str, Any]], preferred_columns: Optional[List[str]] = None) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = list(preferred_columns or [])
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_measure_latency_fps(model: torch.nn.Module, image_size: int, device: str, warmup: int = 5, repeats: int = 20) -> Dict[str, Any]:
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    dummy_img = torch.rand(3, int(image_size), int(image_size), device=dev)
    res = _call_compat(measure_latency, model=model, images=[dummy_img], device=str(dev), warmup=warmup, repeats=repeats)
    lat = res.get("latency_ms_per_image", res.get("latency_ms")) if isinstance(res, dict) else res
    fps = res.get("fps") if isinstance(res, dict) else (1000.0 / float(lat) if lat else "NA")
    return {
        "latency_ms_per_image": format_metric_or_na(lat, 3),
        "fps": format_metric_or_na(fps, 3),
        "num_parameters": int(count_parameters(model)),
        "device": str(dev),
    }


def report_trial(
    trial_dir: Path,
    trial_record: Dict[str, Any],
    config_snapshot: Dict[str, Any],
    epoch_history: List[Dict[str, Any]],
    summary_csv_path: Optional[Path] = None,
    wandb_run: Optional[Any] = None,
) -> Dict[str, Any]:
    """Lưu config.yaml, training_history.csv, metrics_summary.json và log artifact lên W&B."""
    trial_dir.mkdir(parents=True, exist_ok=True)

    with open(trial_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(sanitize_for_yaml(config_snapshot), f, allow_unicode=True, sort_keys=False)

    hist_path = trial_dir / "training_history.csv"
    if epoch_history:
        mapped_hist = []
        for r in epoch_history:
            item = {
                "experiment_id": r.get("experiment_id", trial_record.get("experiment_id", "")),
                "model": r.get("model", trial_record.get("model", "")),
                "experiment_type": trial_record.get("experiment_type", "OPTUNA"),
                "fold": r.get("fold", trial_record.get("fold", 1)),
                "seed": r.get("seed", trial_record.get("seed", 42)),
                "epoch": r.get("epoch", 0),
                "train_loss": r.get("train_loss", "NA"),
                "val_loss": r.get("val_loss", "NA"),
                "val_map50": r.get("val_map_50", "NA"),
                "val_map50_95": r.get("val_map_50_95", "NA"),
                "val_precision": r.get("val_precision", "NA"),
                "val_recall": r.get("val_recall", "NA"),
                "lr": r.get("learning_rate", "NA"),
                "epoch_time_s": r.get("epoch_time_sec", "NA"),
                "cumulative_time_s": r.get("cumulative_time_sec", "NA"),
                "gpu_mem_mb": r.get("peak_vram_mb", "NA"),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "wandb_url": trial_record.get("wandb_run_url", ""),
            }
            mapped_hist.append({k: item.get(k, "NA") for k in HISTORY_COLUMNS})
        export_history_csv(mapped_hist, hist_path)

    clean_record = sanitize_for_yaml(trial_record)
    summary_path = trial_dir / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(clean_record, f, ensure_ascii=False, indent=2)

    if summary_csv_path is not None:
        existing_rows: List[Dict[str, Any]] = []
        if summary_csv_path.exists():
            with open(summary_csv_path, "r", encoding="utf-8", newline="") as f:
                existing_rows = list(csv.DictReader(f))
        exp_id = str(clean_record.get("experiment_id", ""))
        existing_rows = [r for r in existing_rows if str(r.get("experiment_id", "")) != exp_id]
        existing_rows.append({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in clean_record.items()})
        write_csv_rows(summary_csv_path, existing_rows)

    if wandb_run is not None:
        exp_id = str(clean_record.get("experiment_id", "trial"))
        log_artifact(wandb_run, summary_path, name=f"{exp_id}_summary", artifact_type="trial_report")
        if hist_path.exists():
            log_artifact(wandb_run, hist_path, name=f"{exp_id}_history", artifact_type="history")

    return clean_record


def run_training_trial(
    *,
    experiment_id: str,
    experiment_type: str,
    model_name: str,
    build_model_fn: Callable[[Dict[str, Any]], torch.nn.Module],
    common_cfg: Dict[str, Any],
    base_model_cfg: Dict[str, Any],
    hyperparams: Dict[str, Any],
    fold: int,
    max_epochs: int,
    patience: Optional[int],
    output_dir: Path,
    optimizer_builder_fn: Optional[Callable[..., torch.optim.Optimizer]] = None,
    device: str = "cuda",
    seed: int = 42,
    max_train_batches: Optional[int] = None,
    augment_train: bool = True,
    num_workers: int = 2,
    wandb_mode: Optional[str] = None,
    wandb_group: Optional[str] = None,
    wandb_tags: Optional[List[str]] = None,
    optuna_trial: Optional[optuna.Trial] = None,
    summary_csv_path: Optional[Path] = None,
    save_checkpoints: bool = True,
    measure_latency_flag: bool = True,
) -> Dict[str, Any]:
    set_reproducible_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    opt_builder = optimizer_builder_fn or default_optimizer_builder

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    run_config = copy.deepcopy(base_model_cfg)
    run_config.setdefault("train", {}).update({
        "optimizer": hyperparams.get("optimizer", run_config["train"].get("optimizer")),
        "lr": float(hyperparams.get("learning_rate", run_config["train"].get("lr", 0.001))),
        "weight_decay": float(hyperparams.get("weight_decay", run_config["train"].get("weight_decay", 0.0005))),
        "batch_size": int(hyperparams.get("batch_size", run_config["train"].get("batch_size", 4))),
        "max_epochs": int(max_epochs),
    })

    wb_cfg = common_cfg.get("wandb") or {}
    effective_wb_mode = wandb_mode or os.environ.get("WANDB_MODE") or wb_cfg.get("mode") or "online"
    wandb_run = None
    if effective_wb_mode != "disabled":
        wb_candidates = {
            "config": sanitize_for_yaml(run_config),
            "experiment_id": experiment_id,
            "run_name": experiment_id,
            "name": experiment_id,
            "project": os.environ.get("WANDB_PROJECT") or wb_cfg.get("project", "pool-drowning-detection"),
            "entity": os.environ.get("WANDB_ENTITY") or wb_cfg.get("entity"),
            "mode": effective_wb_mode,
            "group": wandb_group or f"{model_name}_{experiment_type.lower()}",
            "tags": wandb_tags or [model_name, experiment_type.lower(), f"fold{fold}"],
        }
        wb_accepted = inspect.signature(init_wandb_run).parameters
        wandb_run = init_wandb_run(**{k: v for k, v in wb_candidates.items() if k in wb_accepted and v is not None})
    wandb_url = getattr(wandb_run, "url", "") if wandb_run is not None else ""

    eval_thr = float(((base_model_cfg.get("inference") or {}).get("eval_score_threshold")) or 0.001)
    evaluator = Evaluator(iou_thresholds=(common_cfg.get("evaluation") or {}).get("iou_thresholds"), score_threshold=eval_thr)
    early_stopper = EarlyStopping(patience=int(patience), min_delta=1.0e-4, mode="max") if (patience and int(patience) >= 1) else None

    epoch_history: List[Dict[str, Any]] = []
    best_val_map_50_95: Optional[float] = None
    best_metrics: Dict[str, Any] = {}
    best_epoch, num_params = 0, 0
    peak_vram_mb: Any = "NA"
    latency_ms: Any = "NA"
    fps_val: Any = "NA"
    status, notes = "COMPLETE", ""
    pruned_msg: Optional[str] = None
    failure_summary: Optional[str] = None

    model: Optional[torch.nn.Module] = None
    optimizer: Optional[torch.optim.Optimizer] = None
    ckpt_dir = output_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path, last_ckpt_path = ckpt_dir / "best.pt", ckpt_dir / "last.pt"
    start_time = time.perf_counter()

    try:
        model = build_model_fn(run_config).to(dev)
        num_params = int(count_parameters(model))
        optimizer = opt_builder(model, hyperparams, run_config)

        meta = getattr(model, "meta", {}) or {}
        model_sec = run_config.get("model", {})
        image_size = int(meta.get("min_size", model_sec.get("min_size", model_sec.get("input_size", 640))))
        internal_norm = bool(meta.get("internal_normalize", model_sec.get("internal_normalize", True)))
        label_offset = int((run_config.get("dataset") or {}).get("label_offset", 0))

        train_loader, val_loader = build_dev_dataloaders(
            common_cfg=common_cfg, fold=fold, batch_size=run_config["train"]["batch_size"],
            image_size=image_size, internal_normalize=internal_norm, label_offset=label_offset,
            augment_train=augment_train, num_workers=num_workers,
        )
        if max_train_batches is not None:
            train_loader = _MaxBatchesDataLoader(train_loader, max_batches=max_train_batches)

        for epoch in range(1, int(max_epochs) + 1):
            ep_t0 = time.perf_counter()
            train_res = _call_compat(train_one_epoch, model=model, dataloader=train_loader, data_loader=train_loader, optimizer=optimizer, device=str(dev), epoch=epoch)
            val_res = _call_compat(validate_one_epoch, model=model, dataloader=val_loader, data_loader=val_loader, device=str(dev), epoch=epoch)
            det_res = _call_compat(evaluator.evaluate, model=model, dataloader=val_loader, data_loader=val_loader, device=str(dev))

            train_loss = train_res.get("train_loss", train_res.get("loss")) if isinstance(train_res, dict) else train_res
            val_loss = val_res.get("val_loss", val_res.get("loss")) if isinstance(val_res, dict) else val_res
            m50_95 = det_res.get("map_50_95", det_res.get("mAP_50_95"))
            m50 = det_res.get("map_50", det_res.get("mAP_50"))

            if dev.type == "cuda":
                peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2), 2)

            now = time.perf_counter()
            row = {
                "experiment_id": experiment_id,
                "epoch": epoch,
                "train_loss": format_metric_or_na(train_loss),
                "val_loss": format_metric_or_na(val_loss),
                "val_map_50": format_metric_or_na(m50),
                "val_map_50_95": format_metric_or_na(m50_95),
                "val_precision": format_metric_or_na(det_res.get("precision")),
                "val_recall": format_metric_or_na(det_res.get("recall")),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "epoch_time_sec": round(now - ep_t0, 3),
                "cumulative_time_sec": round(now - start_time, 3),
                "peak_vram_mb": peak_vram_mb,
                "seed": int(seed),
                "fold": int(fold),
                "model": model_name,
            }
            epoch_history.append(row)
            if wandb_run is not None:
                numeric_row = {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                log_epoch_metrics(wandb_run, numeric_row, step=epoch)

            print(f"[{experiment_id}] Ep {epoch}/{max_epochs} | loss={row['train_loss']}/{row['val_loss']} | mAP@50:95={row['val_map_50_95']} | mAP@50={row['val_map_50']}")

            if not is_missing_metric(m50_95):
                m50_95_f = float(m50_95)
                if best_val_map_50_95 is None or m50_95_f > best_val_map_50_95:
                    best_val_map_50_95 = m50_95_f
                    best_epoch = epoch
                    best_metrics = dict(row)
                    if save_checkpoints:
                        _call_compat(save_checkpoint, path=best_ckpt_path, checkpoint_path=best_ckpt_path, filepath=best_ckpt_path, model=model, optimizer=optimizer, epoch=epoch, best_metric=best_val_map_50_95, metric=best_val_map_50_95, config=run_config, seed=seed)

            if save_checkpoints:
                _call_compat(save_checkpoint, path=last_ckpt_path, checkpoint_path=last_ckpt_path, filepath=last_ckpt_path, model=model, optimizer=optimizer, epoch=epoch, best_metric=best_val_map_50_95 or "NA", metric=best_val_map_50_95 or "NA", config=run_config, seed=seed)

            if optuna_trial is not None and not is_missing_metric(m50_95):
                optuna_trial.report(float(m50_95), step=epoch)
                if optuna_trial.should_prune():
                    status, pruned_msg = "PRUNED", f"Pruned at epoch {epoch}"
                    notes = pruned_msg
                    break

            if early_stopper is not None and not is_missing_metric(m50_95) and early_stopper.step(float(m50_95)):
                notes = f"Early stopped at epoch {epoch} (best_epoch={best_epoch})"
                break

        if status == "COMPLETE" and measure_latency_flag and model is not None:
            lat_info = safe_measure_latency_fps(model=model, image_size=image_size, device=str(dev))
            latency_ms, fps_val = lat_info["latency_ms_per_image"], lat_info["fps"]

    except (torch.cuda.OutOfMemoryError, FloatingPointError, RuntimeError, ValueError, TypeError) as exc:
        print(f"\n[LỖI CHI TIẾT TẠI {experiment_id}]\n" + traceback.format_exc())
        status = "FAIL"
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or ("out of memory" in str(exc).lower())
        notes = f"{'CUDA_OOM' if is_oom else type(exc).__name__}: {exc}"
        failure_summary = notes
        print(f"[{experiment_id}] FAIL -> {notes}")

    finally:
        del model, optimizer
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()

        has_best = best_val_map_50_95 is not None and best_epoch >= 1
        trial_record: Dict[str, Any] = {
            "experiment_id": experiment_id,
            "model": model_name,
            "experiment_type": experiment_type,
            "trial_number": int(optuna_trial.number) if optuna_trial is not None else -1,
            "fold": int(fold),
            "seed": int(seed),
            "status": status,
            "optimizer": hyperparams.get("optimizer"),
            "learning_rate": hyperparams.get("learning_rate"),
            "weight_decay": hyperparams.get("weight_decay"),
            "batch_size": hyperparams.get("batch_size"),
            "best_epoch": int(best_epoch) if has_best else "NA",
            "best_val_map_50": format_metric_or_na(best_metrics.get("val_map_50")) if has_best else "NA",
            "best_val_map_50_95": format_metric_or_na(best_val_map_50_95) if has_best else "NA",
            "precision": format_metric_or_na(best_metrics.get("val_precision")) if has_best else "NA",
            "recall": format_metric_or_na(best_metrics.get("val_recall")) if has_best else "NA",
            "latency_ms_per_image": latency_ms,
            "fps": fps_val,
            "num_parameters": num_params if num_params > 0 else "NA",
            "peak_vram_mb": peak_vram_mb,
            "train_time_sec": round(time.perf_counter() - start_time, 3),
            "epochs_ran": len(epoch_history),
            "device": str(dev),
            "gpu_name": gpu_name,
            "checkpoint_path": str(best_ckpt_path) if (save_checkpoints and best_ckpt_path.exists()) else "",
            "wandb_run_url": wandb_url,
            "notes": notes,
        }

        report_trial(output_dir, trial_record, run_config, epoch_history, summary_csv_path, wandb_run)
        if wandb_run is not None:
            wandb_run.finish(exit_code=0 if status != "FAIL" else 1)

    if pruned_msg is not None:
        raise optuna.TrialPruned(pruned_msg) from None
    if failure_summary is not None:
        raise RuntimeError(failure_summary) from None
    if best_val_map_50_95 is None:
        raise RuntimeError(f"[{experiment_id}] Không thu được val_map_50_95 hợp lệ.") from None

    return trial_record


def make_objective(
    *,
    model_name: str,
    build_model_fn: Callable[[Dict[str, Any]], torch.nn.Module],
    suggest_params_fn: Callable[[optuna.Trial, Dict[str, Any]], Dict[str, Any]],
    common_cfg: Dict[str, Any],
    base_model_cfg: Dict[str, Any],
    search_cfg: Dict[str, Any],
    study_dir: str | Path,
    trials_csv_path: str | Path,
    optimizer_builder_fn: Optional[Callable[..., torch.optim.Optimizer]] = None,
    device: str = "cuda",
    num_workers: int = 2,
    wandb_mode: Optional[str] = None,
) -> Callable[[optuna.Trial], float]:
    """Khởi tạo hàm objective(trial) chuẩn cho Optuna study trên Development fold."""
    study_root, trials_csv = Path(study_dir), Path(trials_csv_path)
    budget = search_cfg.get("search_budget", {})
    max_epochs = int(budget.get("max_epochs_per_trial", 15))
    patience = int(budget.get("early_stopping_patience", 4))
    screening_fold = int(budget.get("screening_fold", 1))
    base_seed = int((search_cfg.get("fixed_during_search") or {}).get("seed", common_cfg.get("seed", 42)))

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params_fn(trial, search_cfg)
        experiment_id = format_experiment_id(
            model_name=model_name, exp_tag=f"optuna_trial_{trial.number:03d}",
            fold=screening_fold, seed=base_seed, common_cfg=common_cfg, base_model_cfg=base_model_cfg,
        )
        trial_dir = study_root / experiment_id
        trial.set_user_attr("experiment_id", experiment_id)
        trial.set_user_attr("trial_dir", str(trial_dir))

        record = run_training_trial(
            experiment_id=experiment_id, experiment_type="OPTUNA", model_name=model_name,
            build_model_fn=build_model_fn, common_cfg=common_cfg, base_model_cfg=base_model_cfg,
            hyperparams=params, fold=screening_fold, max_epochs=max_epochs, patience=patience,
            output_dir=trial_dir, optimizer_builder_fn=optimizer_builder_fn, device=device,
            seed=base_seed, num_workers=num_workers, wandb_mode=wandb_mode,
            wandb_group=f"{model_name}_optuna", optuna_trial=trial, summary_csv_path=trials_csv,
        )
        trial.set_user_attr("wandb_run_url", record.get("wandb_run_url", ""))
        return float(record["best_val_map_50_95"])

    return objective