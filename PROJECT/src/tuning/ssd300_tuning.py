"""D02 - Baseline nhanh, Optuna và xác nhận 3 fold cho SSD300 (owner: Danh).

Chạy từ thư mục PROJECT:
    python -m src.tuning.ssd300_tuning baseline
    python -m src.tuning.ssd300_tuning optuna
    python -m src.tuning.ssd300_tuning confirm
Trên Kaggle thêm: --data-root /kaggle/input/<dataset> --wandb online
"""
import argparse
import copy
import json
import platform
import statistics
import time
from pathlib import Path

import optuna
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.data.collate import collate_fn
from src.data.dataset import DrowningDetectionDataset
from src.data.transforms import build_transforms
from src.evaluation.evaluator import Evaluator
from src.models.ssd300 import build_ssd300
from src.training.checkpoint import save_best_checkpoint
from src.training.early_stopping import EarlyStopping
from src.training.engine import train_one_epoch, validate_one_epoch
from src.training.wandb_logger import finish_run, init_wandb_run, log_epoch_metrics
from src.tuning.objective import make_objective
from src.tuning.ssd300_search_space import suggest_ssd300_params
from src.utils.config import load_yaml
from src.utils.seed import set_seed

BASELINE_CONFIG = "configs/baselines/ssd300.yaml"
SEARCH_CONFIG = "configs/searches/ssd300_search.yaml"
BEST_CONFIG = "configs/selected/ssd300_best.yaml"
EXP_DIR = Path("experiments/ssd300")
TABLE_DIR = Path("reports/tables/hyperparameter_study")
FIG_DIR = Path("reports/figures/hyperparameter_study/ssd300")
STUDY_NAME = "ssd300_optuna_v1"


# ---------------------------------------------------------------- config / data
def load_config(path):
    """Đọc YAML, nếu có _base_ thì gộp với file gốc (file con ghi đè)."""
    cfg = load_yaml(path)
    base = cfg.pop("_base_", None)
    if base is None:
        return cfg
    merged = load_config(Path(path).parent / base)
    for key, value in cfg.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def make_loaders(args, fold, batch_size, image_size, max_train_batches=None, seed=42):
    root = Path(args.data_root)
    common = dict(coco_json=root / "processed/annotations_coco.json",
                  image_root=root / "raw/images",
                  manifest_csv=root / "splits/video_group_manifest.csv",
                  mapping_csv=root / "metadata/video_mapping.csv")
    train_ds = DrowningDetectionDataset(split="train", fold=fold,
                                        transforms=build_transforms(train=True, image_size=image_size),
                                        **common)
    val_ds = DrowningDetectionDataset(split="val", fold=fold,
                                      transforms=build_transforms(train=False, image_size=image_size),
                                      **common)
    g = torch.Generator().manual_seed(seed)
    if max_train_batches:   # chỉ dùng cho smoke baseline: lấy ngẫu nhiên max_train_batches batch
        idx = torch.randperm(len(train_ds), generator=g)[:max_train_batches * batch_size]
        train_ds = Subset(train_ds, idx.tolist())
    if args.limit_images:   # chỉ để debug trên máy yếu
        train_ds = Subset(train_ds, range(min(args.limit_images, len(train_ds))))
        val_ds = Subset(val_ds, range(min(args.limit_images, len(val_ds))))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g,
                              collate_fn=collate_fn, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=args.num_workers)
    return train_loader, val_loader


def make_optimizer(name, model, lr, weight_decay):
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"optimizer không hỗ trợ: {name}")


def device_info(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or "cpu"


# ---------------------------------------------------------------- 1 lần train
def train_and_validate(model, params, args, fold, max_epochs, patience, monitor,
                       experiment_type, out_dir, trial=None, max_train_batches=None, seed=42):
    """Train 1 run, đánh giá val mỗi epoch, lưu best.pt, log CSV/W&B.

    params gồm: optimizer, learning_rate, weight_decay, batch_size.
    Trả dict metric của epoch tốt nhất (theo monitor) + thông tin run.
    """
    device = torch.device(args.device)
    image_size = args.image_size
    train_loader, val_loader = make_loaders(args, fold, params["batch_size"], image_size,
                                            max_train_batches, seed)
    optimizer = make_optimizer(params["optimizer"], model, params["learning_rate"],
                               params["weight_decay"])
    # Evaluator bản mới của Tiến: không cần đường dẫn COCO, ground truth lấy từ dataloader
    evaluator = Evaluator()
    early = EarlyStopping(patience=patience, mode="max")

    snapshot = {"model": "ssd300", "params": params, "fold": fold, "seed": seed,
                "max_epochs": max_epochs, "patience": patience, "monitor": monitor,
                "max_train_batches": max_train_batches, "pretrained": model.pretrained_info,
                "image_size": image_size, "device": device_info(device),
                "trial": trial.number if trial is not None else None}
    run = init_wandb_run(snapshot, "ssd300", experiment_type, fold, seed, out_dir, mode=args.wandb)
    if trial is not None:   # ghi trước để trial bị prune/lỗi vẫn truy được run
        trial.set_user_attr("experiment_id", run.name)
        trial.set_user_attr("wandb_url", run.url)

    best, best_row, status = None, None, "completed"
    t_start = time.perf_counter()
    try:
        for epoch in range(1, max_epochs + 1):
            t0 = time.perf_counter()
            tr = train_one_epoch(model, train_loader, optimizer, device=device, max_grad_norm=10.0)
            va = validate_one_epoch(model, val_loader, device=device)
            m = evaluator.evaluate(model, val_loader, device=args.device)
            # tên cột trong history giữ như D02 (val_map50...) để log cũ và mới cùng một kiểu
            row = {"train_loss": tr["train_loss"], "val_loss": va["val_loss"],
                   "val_map50": m["map_50"], "val_map50_95": m["map_50_95"],
                   "val_precision": m["precision"], "val_recall": m["recall"],
                   "lr": optimizer.param_groups[0]["lr"],
                   "epoch_time_s": time.perf_counter() - t0}
            log_epoch_metrics(run, epoch, row)
            print(f"[{run.name}] epoch {epoch}: loss {row['train_loss']:.3f}/{row['val_loss']:.3f} "
                  f"mAP50 {row['val_map50']:.3f} mAP50-95 {row['val_map50_95']:.3f}")

            score = row[monitor]
            if best is None or score > best:
                best, best_row = score, {**row, "epoch": epoch}
                # trial Optuna không lưu optimizer để đỡ tốn ổ đĩa (mỗi trial ~100MB thay vì ~200MB)
                save_best_checkpoint(run.out_dir / "best.pt", model,
                                     None if trial is not None else optimizer, epoch=epoch,
                                     best_metric=score, config=snapshot, seed=seed,
                                     early_stopping_state=early.state_dict(),
                                     pretrained_info=model.pretrained_info, experiment_id=run.name)

            if trial is not None:
                trial.report(score, epoch)
                if trial.should_prune():
                    status = "pruned"
                    raise optuna.TrialPruned(f"pruned ở epoch {epoch}")
            if early.step(score):
                status = "early_stopped"
                break
    except optuna.TrialPruned:
        raise
    except Exception as e:   # ghi lỗi lại rồi báo tiếp ra ngoài (OOM, NaN, ...)
        status = f"failed: {type(e).__name__}: {e}"
        raise
    finally:
        summary = {"experiment_id": run.name, "status": status, "fold": fold, "params": params,
                   "monitor": monitor, "best_score": best, "best_epoch": (best_row or {}).get("epoch"),
                   "best_row": best_row, "train_time_s": time.perf_counter() - t_start,
                   "device": device_info(device), "torch": torch.__version__,
                   "pretrained": model.pretrained_info, "wandb_url": run.url}
        (run.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
        finish_run(run, {"best_" + monitor: best, "status": status})

    result = {k: v for k, v in best_row.items() if k != "epoch"}
    result.update(best_epoch=best_row["epoch"], experiment_id=run.name, wandb_url=run.url,
                  train_time_s=summary["train_time_s"], status=status)
    return result


# ---------------------------------------------------------------- 3 bước của D02
def cmd_baseline(args):
    """Bước 1: smoke baseline (pretrained, 3 epochs, tối đa 30 batch), chỉ để kiểm pipeline."""
    cfg = load_config(BASELINE_CONFIG)
    tr = cfg["training"]
    set_seed(cfg["baseline_run"]["seed"])
    model = build_ssd300(cfg["model"])
    params = {"optimizer": tr["optimizer"], "learning_rate": tr["learning_rate"],
              "weight_decay": tr["weight_decay"], "batch_size": tr["batch_size"]}
    result = train_and_validate(
        model, params, args, fold=cfg["baseline_run"]["fold"],
        max_epochs=args.max_epochs or tr["epochs"], patience=tr["early_stopping"]["patience"],
        monitor=tr["early_stopping"]["monitor"], experiment_type="baseline",
        out_dir=EXP_DIR / "baseline", max_train_batches=tr["max_train_batches"],
        seed=cfg["baseline_run"]["seed"])
    print("Baseline xong:", json.dumps(result, indent=2, default=str))


def get_study(search):
    opt = search["optuna"]
    (EXP_DIR / "optuna").mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(EXP_DIR / 'optuna' / 'ssd300_study.db').as_posix()}"
    # Không dùng run_study() của src/tuning/runner.py vì hàm đó chưa nhận sampler/pruner
    return optuna.create_study(
        study_name=STUDY_NAME, storage=storage, load_if_exists=True,
        direction=search["experiment"]["direction"],
        sampler=optuna.samplers.TPESampler(seed=search["fixed_during_search"]["seed"],
                                           n_startup_trials=opt["n_startup_trials"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=opt["n_startup_trials"],
                                           n_warmup_steps=opt["n_warmup_steps"]))


def cmd_optuna(args):
    """Bước 2: Optuna TPE + MedianPruner trên Development fold 1 (không dùng Test)."""
    search = load_config(SEARCH_CONFIG)
    base = load_config(BASELINE_CONFIG)
    budget = search["search_budget"]
    seed = search["fixed_during_search"]["seed"]
    study = get_study(search)

    def build_model(params):
        set_seed(seed)
        return build_ssd300(base["model"])

    def run_trial(model, params, trial):
        return train_and_validate(
            model, params, args, fold=budget["screening_fold"],
            max_epochs=args.max_epochs or budget["max_epochs_per_trial"],
            patience=budget["early_stopping_patience"], monitor="val_map50_95",
            experiment_type="hpo", out_dir=EXP_DIR / "optuna", trial=trial, seed=seed)

    objective = make_objective("ssd300", build_model, run_trial,
                               lambda t: suggest_ssd300_params(t, search["search_space"]))
    max_trials = args.n_trials or search["experiment"]["max_trials"]
    remaining = max_trials - len(study.trials)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining,
                       timeout=(args.timeout_min or search["experiment"]["timeout_minutes"]) * 60,
                       catch=(RuntimeError, FloatingPointError, ValueError), gc_after_trial=True)
    export_study(study)


def export_study(study):
    """Lưu bảng trial, bảng khảo sát từng yếu tố và biểu đồ."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs",
                                       "datetime_start", "duration"))
    df.to_csv(EXP_DIR / "optuna" / "trials.csv", index=False)
    df.to_csv(TABLE_DIR / "ssd300_optuna_trials.csv", index=False)
    print(df[["number", "value", "state"]].to_string(index=False))

    # Khảo sát từng yếu tố: mỗi giá trị của tham số -> số trial, mean/max val_map50_95
    done = df[df["state"] == "COMPLETE"].copy()
    rows = []
    if len(done):
        done["params_learning_rate"] = pd.cut(done["params_learning_rate"], [0, 1e-4, 1e-3, 1],
                                              labels=["1e-5..1e-4", "1e-4..1e-3", "1e-3..1e-2"]).astype(str)
        for col in [c for c in done.columns if c.startswith("params_")]:
            for value, g in done.groupby(col):
                rows.append({"param": col.replace("params_", ""), "value": value, "n_trials": len(g),
                             "mean_val_map50_95": g["value"].mean(), "max_val_map50_95": g["value"].max()})
    screening = pd.DataFrame(rows)
    screening.to_csv(TABLE_DIR / "ssd300_screening.csv", index=False)
    (EXP_DIR / "hyperparameter_study").mkdir(parents=True, exist_ok=True)
    screening.to_csv(EXP_DIR / "hyperparameter_study" / "ssd300_screening.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from optuna.visualization import matplotlib as ovm
    plots = {"optimization_history": ovm.plot_optimization_history,
             "param_importances": ovm.plot_param_importances,
             "slice": ovm.plot_slice,
             "intermediate_values": ovm.plot_intermediate_values}
    for name, fn in plots.items():
        try:
            ax = fn(study)
            fig = ax.flatten()[0].figure if hasattr(ax, "flatten") else ax.figure
            fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:   # vd chưa đủ trial COMPLETE để tính importance
            print(f"Bỏ qua biểu đồ {name}: {e}")


def cmd_confirm(args):
    """Bước 3: chạy best trial trên fold 1, 2, 3 -> mean ± std, ghi configs/selected/ssd300_best.yaml."""
    search = load_config(SEARCH_CONFIG)
    base = load_config(BASELINE_CONFIG)
    budget = search["search_budget"]
    seed = search["fixed_during_search"]["seed"]
    study = get_study(search)
    best = study.best_trial
    params = dict(best.params)
    print(f"Best trial #{best.number}: val_map50_95 = {best.value:.4f}, params = {params}")

    rows = []
    for fold in budget["confirm_folds"]:
        set_seed(seed)
        model = build_ssd300(base["model"])
        r = train_and_validate(model, params, args, fold=fold,
                               max_epochs=args.max_epochs or budget["max_epochs_per_trial"],
                               patience=budget["early_stopping_patience"], monitor="val_map50_95",
                               experiment_type="hpo", out_dir=EXP_DIR / "hyperparameter_study" / "confirm",
                               seed=seed)
        rows.append({"fold": fold, **r})
    df = pd.DataFrame(rows)
    df.to_csv(EXP_DIR / "hyperparameter_study" / "confirm_3fold.csv", index=False)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE_DIR / "ssd300_confirm_3fold.csv", index=False)

    scores = df["val_map50_95"].tolist()
    mean = statistics.mean(scores)
    std = statistics.stdev(scores) if len(scores) > 1 else 0.0
    print(f"3-fold val_map50_95 = {mean:.4f} ± {std:.4f}")

    selected = {
        "_base_": "../baselines/ssd300.yaml",
        "status": "SELECTED_DEVELOPMENT_ONLY",
        "model": copy.deepcopy(base["model"]),
        "training": {"optimizer": params["optimizer"], "learning_rate": params["learning_rate"],
                     "weight_decay": params["weight_decay"], "batch_size": params["batch_size"],
                     "epochs": budget["max_epochs_per_trial"], "max_train_batches": None,
                     "early_stopping": {"monitor": "val_map50_95", "mode": "max",
                                        "patience": budget["early_stopping_patience"]}},
        "evidence": {
            "study_name": STUDY_NAME,
            "best_trial": best.number,
            "experiment_id": best.user_attrs.get("experiment_id"),
            "wandb_run_url": best.user_attrs.get("wandb_url"),
            "trial_val_map50_95_fold1": best.value,
            "development_cv_mean": mean,
            "development_cv_std": std,
            "confirm_runs": [{"fold": int(r["fold"]), "experiment_id": r["experiment_id"],
                              "wandb_url": r["wandb_url"], "val_map50_95": float(r["val_map50_95"])}
                             for r in rows],
            "selection_rationale": (f"Trial #{best.number} có val_map50_95 cao nhất trên fold 1 trong "
                                    f"{len(study.trials)} trial Optuna (TPE + MedianPruner); xác nhận "
                                    f"3 fold Development đạt {mean:.4f} ± {std:.4f}. Không dùng Test."),
        },
    }
    Path(BEST_CONFIG).write_text(yaml.safe_dump(selected, allow_unicode=True, sort_keys=False),
                                 encoding="utf-8")
    print("Đã ghi", BEST_CONFIG)


def main():
    p = argparse.ArgumentParser(description="D02 - tuning SSD300")
    p.add_argument("step", choices=["baseline", "optuna", "confirm", "export"])
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--image-size", type=int, default=300)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--wandb", default="offline", choices=["online", "offline", "disabled"])
    p.add_argument("--n-trials", type=int, default=None, help="mặc định lấy max_trials trong YAML")
    p.add_argument("--timeout-min", type=int, default=None)
    p.add_argument("--max-epochs", type=int, default=None, help="chỉ để debug, ghi đè số epoch")
    p.add_argument("--limit-images", type=int, default=None, help="chỉ để debug, cắt bớt ảnh")
    args = p.parse_args()

    if args.step == "baseline":
        cmd_baseline(args)
    elif args.step == "optuna":
        cmd_optuna(args)
    elif args.step == "confirm":
        cmd_confirm(args)
    else:
        export_study(get_study(load_config(SEARCH_CONFIG)))


if __name__ == "__main__":
    main()
