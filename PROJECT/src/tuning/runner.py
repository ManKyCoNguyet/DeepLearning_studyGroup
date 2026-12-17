from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import optuna
import torch
import yaml

from src.tuning.objective import (
    default_optimizer_builder,
    format_experiment_id,
    is_missing_metric,
    make_objective,
    run_training_trial,
    safe_measure_latency_fps,
    sanitize_for_yaml,
    write_csv_rows,
)


def _load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return dict(yaml.safe_load(f) or {})


def _resolve_model_hooks(model_name: str) -> Dict[str, Any]:
    key = model_name.strip().lower()
    m_mod = importlib.import_module(f"src.models.{key}")
    s_mod = importlib.import_module(f"src.tuning.{key}_search_space")
    return {
        "build_model_fn": getattr(m_mod, f"build_{key}"),
        "suggest_params_fn": getattr(s_mod, f"suggest_{key}_params"),
        "optimizer_builder_fn": getattr(s_mod, f"build_{key}_optimizer", default_optimizer_builder),
        "screening_candidates_fn": getattr(s_mod, f"get_{key}_screening_candidates", lambda _cfg=None: []),
        "default_baseline_cfg": f"configs/baselines/{key}.yaml",
        "default_search_cfg": f"configs/searches/{key}_search.yaml",
        "default_best_cfg": f"configs/selected/{key}_best.yaml",
    }


def _extract_trial_params(trial: optuna.trial.FrozenTrial) -> Dict[str, Any]:
    raw = dict(trial.params)
    if "learning_rate" not in raw:
        raw["learning_rate"] = float(
            trial.user_attrs.get("learning_rate") or raw.get("lr_sgd") or raw.get("lr_adamw") or raw.get("lr", 0.001)
        )
    return raw


def run_study(
    *,
    model_name: str,
    common_cfg: Dict[str, Any],
    base_model_cfg: Dict[str, Any],
    search_cfg: Dict[str, Any],
    build_model_fn: Optional[Callable[[Dict[str, Any]], torch.nn.Module]] = None,
    suggest_params_fn: Optional[Callable[[optuna.Trial, Dict[str, Any]], Dict[str, Any]]] = None,
    optimizer_builder_fn: Optional[Callable[..., torch.optim.Optimizer]] = None,
    objective_fn: Optional[Callable[[optuna.Trial], float]] = None,
    study_dir: Optional[str | Path] = None,
    trials_csv_path: Optional[str | Path] = None,
    device: str = "cuda",
    num_workers: int = 2,
    wandb_mode: Optional[str] = None,
) -> optuna.Study:
    """Chạy Optuna TPE Study với MedianPruner trên Development Fold."""
    study_path = Path(study_dir or f"experiments/{model_name}/optuna")
    study_path.mkdir(parents=True, exist_ok=True)
    trials_csv = Path(trials_csv_path or f"reports/tables/hyperparameter_study/{model_name}_optuna_trials.csv")

    exp_meta = search_cfg.get("experiment", {})
    opt_cfg = search_cfg.get("optuna", {})
    seed = int((search_cfg.get("fixed_during_search") or {}).get("seed", common_cfg.get("seed", 42)))
    study_name = str(exp_meta.get("name", f"{model_name}_optuna_search"))
    max_trials = int(exp_meta.get("max_trials", 10))
    study_patience = int(opt_cfg.get("study_patience", 5))
    n_startup = int(opt_cfg.get("n_startup_trials", 3))

    study = optuna.create_study(
        study_name=study_name,
        direction=str(exp_meta.get("direction", "maximize")),
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=n_startup, n_warmup_steps=int(opt_cfg.get("n_warmup_steps", 2))),
        storage=f"sqlite:///{(study_path / f'{study_name}.db').resolve()}",
        load_if_exists=True,
    )

    if objective_fn is None:
        hooks = _resolve_model_hooks(model_name)
        objective_fn = make_objective(
            model_name=model_name,
            build_model_fn=build_model_fn or hooks["build_model_fn"],
            suggest_params_fn=suggest_params_fn or hooks["suggest_params_fn"],
            common_cfg=common_cfg,
            base_model_cfg=base_model_cfg,
            search_cfg=search_cfg,
            study_dir=study_path,
            trials_csv_path=trials_csv,
            optimizer_builder_fn=optimizer_builder_fn or hooks["optimizer_builder_fn"],
            device=device,
            num_workers=num_workers,
            wandb_mode=wandb_mode,
        )

    def _on_trial_end(st: optuna.Study, tr: optuna.trial.FrozenTrial) -> None:
        val_str = f"{tr.value:.4f}" if tr.value is not None else "NA"
        print(f"[OPTUNA] Trial {tr.number:03d} ({tr.state.name}) | val_mAP@50:95={val_str}")
        done_vals = [t.value for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
        if study_patience > 0 and len(done_vals) > study_patience:
            if max(done_vals[-study_patience:]) <= max(done_vals[:-study_patience]) + 1e-6:
                st.stop()

    remaining = max(0, max_trials - len(study.trials))
    if remaining > 0:
        study.optimize(
            objective_fn, n_trials=remaining, callbacks=[_on_trial_end],
            catch=(torch.cuda.OutOfMemoryError, FloatingPointError, RuntimeError, ValueError), gc_after_trial=True,
        )

    all_rows: List[Dict[str, Any]] = []
    for t in study.trials:
        trial_dir = t.user_attrs.get("trial_dir")
        summary_file = Path(trial_dir) / "metrics_summary.json" if trial_dir else None
        if summary_file and summary_file.exists():
            with open(summary_file, "r", encoding="utf-8") as f:
                row = json.load(f)
            row["optuna_state"] = t.state.name
            all_rows.append(row)
        else:
            all_rows.append({"trial_number": t.number, "model": model_name, "status": t.state.name, "best_val_map_50_95": round(float(t.value), 6) if t.value is not None else "NA", **_extract_trial_params(t)})
    write_csv_rows(trials_csv, all_rows)
    return study


def run_smoke_baseline(
    *,
    model_name: str,
    build_model_fn: Callable[[Dict[str, Any]], torch.nn.Module],
    optimizer_builder_fn: Callable[..., torch.optim.Optimizer],
    common_cfg: Dict[str, Any],
    baseline_cfg: Dict[str, Any],
    device: str = "cuda",
    num_workers: int = 2,
    wandb_mode: Optional[str] = None,
) -> Dict[str, Any]:
    seed = int(common_cfg.get("seed", 42))
    train_cfg = baseline_cfg.get("train", {})
    hyperparams = {
        "optimizer": str(train_cfg.get("optimizer", "SGD")).upper(),
        "learning_rate": float(train_cfg.get("lr", train_cfg.get("learning_rate", 0.005))),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0005)),
        "batch_size": int(train_cfg.get("batch_size", 4)),
    }
    exp_id = format_experiment_id(model_name=model_name, exp_tag="smoke", fold=1, seed=seed, common_cfg=common_cfg, base_model_cfg=baseline_cfg)
    return run_training_trial(
        experiment_id=exp_id, experiment_type="SMOKE", model_name=model_name,
        build_model_fn=build_model_fn, common_cfg=common_cfg, base_model_cfg=baseline_cfg,
        hyperparams=hyperparams, fold=1, max_epochs=3, patience=None,
        output_dir=Path(f"experiments/{model_name}/baseline") / exp_id,
        optimizer_builder_fn=optimizer_builder_fn, device=device, seed=seed,
        max_train_batches=30, num_workers=num_workers, wandb_mode=wandb_mode,
        summary_csv_path=Path(f"experiments/{model_name}/baseline/baseline_summary.csv"),
    )


def run_single_factor_screening(
    *,
    model_name: str,
    build_model_fn: Callable[[Dict[str, Any]], torch.nn.Module],
    optimizer_builder_fn: Callable[..., torch.optim.Optimizer],
    candidates: List[Dict[str, Any]],
    common_cfg: Dict[str, Any],
    baseline_cfg: Dict[str, Any],
    search_cfg: Dict[str, Any],
    screening_epochs: int = 5,
    device: str = "cuda",
    num_workers: int = 2,
    wandb_mode: Optional[str] = None,
) -> List[Dict[str, Any]]:
    seed = int((search_cfg.get("fixed_during_search") or {}).get("seed", common_cfg.get("seed", 42)))
    fold = int((search_cfg.get("search_budget") or {}).get("screening_fold", 1))
    study_root = Path(f"experiments/{model_name}/hyperparameter_study")
    results: List[Dict[str, Any]] = []

    for item in candidates:
        variant = item["variant"]
        exp_id = format_experiment_id(model_name=model_name, exp_tag=f"screen_{variant}", fold=fold, seed=seed, common_cfg=common_cfg, base_model_cfg=baseline_cfg)
        try:
            rec = run_training_trial(
                experiment_id=exp_id, experiment_type="OPTUNA", model_name=model_name,
                build_model_fn=build_model_fn, common_cfg=common_cfg, base_model_cfg=baseline_cfg,
                hyperparams=item["params"], fold=fold, max_epochs=screening_epochs, patience=3,
                output_dir=study_root / exp_id, optimizer_builder_fn=optimizer_builder_fn,
                device=device, seed=seed, num_workers=num_workers, wandb_mode=wandb_mode,
                save_checkpoints=False,
            )
        except Exception as exc:
            rec = {"experiment_id": exp_id, "model": model_name, "fold": fold, "status": "FAIL", "best_val_map_50_95": "NA", "notes": str(exc), **item["params"]}
        rec.update({"factor_studied": item["factor"], "variant_name": variant, "changed_param": item.get("changed_param", variant)})
        results.append(rec)

    ref_score = next((float(r["best_val_map_50_95"]) for r in results if r.get("variant_name") == "baseline_ref" and not is_missing_metric(r.get("best_val_map_50_95"))), None)
    for r in results:
        m5095 = r.get("best_val_map_50_95")
        if r.get("status") != "COMPLETE" or is_missing_metric(m5095) or ref_score is None:
            r["delta_vs_baseline"] = "NA"
        else:
            r["delta_vs_baseline"] = round(float(m5095) - ref_score, 6)

    write_csv_rows(Path(f"reports/tables/hyperparameter_study/{model_name}_screening.csv"), results)
    return results


def generate_study_plots(model_name: str, optuna_trials_csv: Path, figures_dir: Path) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not optuna_trials_csv.exists():
        return []
    with open(optuna_trials_csv, "r", encoding="utf-8", newline="") as f:
        o_rows = list(csv.DictReader(f))
    if not o_rows:
        return []

    figures_dir.mkdir(parents=True, exist_ok=True)
    t_nums = [int(r["trial_number"]) for r in o_rows]
    vals = [float(r["best_val_map_50_95"]) if not is_missing_metric(r.get("best_val_map_50_95")) else np.nan for r in o_rows]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t_nums, vals, marker="o", color="#2563eb", label="Trial Val mAP@50:95")
    ax.set_xlabel("Optuna Trial")
    ax.set_ylabel("Val mAP@50:95")
    ax.set_title(f"{model_name}: Optuna Optimization History")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    p_out = figures_dir / f"{model_name}_optuna_history.png"
    fig.savefig(p_out, dpi=200)
    plt.close(fig)
    return [str(p_out)]


def confirm_best_and_export_config(
    *,
    model_name: str,
    study: optuna.Study,
    build_model_fn: Callable[[Dict[str, Any]], torch.nn.Module],
    optimizer_builder_fn: Callable[..., torch.optim.Optimizer],
    common_cfg: Dict[str, Any],
    baseline_cfg: Dict[str, Any],
    search_cfg: Dict[str, Any],
    best_yaml_path: Path,
    device: str = "cuda",
    num_workers: int = 2,
    wandb_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Xác nhận best trial qua 3 folds Development và ghi configs/selected/<model>_best.yaml."""
    best_trial = study.best_trial
    best_params = _extract_trial_params(best_trial)

    budget = search_cfg.get("search_budget", {})
    confirm_folds = [int(f) for f in budget.get("confirm_folds", [1, 2, 3])]
    max_epochs = int(budget.get("max_epochs_per_trial", 15))
    patience = int(budget.get("early_stopping_patience", 4))
    seed = int((search_cfg.get("fixed_during_search") or {}).get("seed", common_cfg.get("seed", 42)))

    confirm_root = Path(f"experiments/{model_name}/optuna/best_3fold_confirmation")
    confirm_csv = confirm_root / "confirmation_3fold_summary.csv"
    confirm_records: List[Dict[str, Any]] = []

    for fold in confirm_folds:
        exp_id = format_experiment_id(model_name=model_name, exp_tag=f"confirm_trial_{best_trial.number:03d}", fold=fold, seed=seed, common_cfg=common_cfg, base_model_cfg=baseline_cfg)
        try:
            rec = run_training_trial(
                experiment_id=exp_id, experiment_type="OPTUNA", model_name=model_name,
                build_model_fn=build_model_fn, common_cfg=common_cfg, base_model_cfg=baseline_cfg,
                hyperparams=best_params, fold=fold, max_epochs=max_epochs, patience=patience,
                output_dir=confirm_root / exp_id, optimizer_builder_fn=optimizer_builder_fn,
                device=device, seed=seed, num_workers=num_workers, wandb_mode=wandb_mode,
                summary_csv_path=confirm_csv,
            )
        except Exception as exc:
            rec = {"experiment_id": exp_id, "fold": fold, "status": "FAIL", "best_val_map_50_95": "NA", "best_val_map_50": "NA", "notes": str(exc)}
        confirm_records.append(rec)

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    prof_model = build_model_fn(copy.deepcopy(baseline_cfg)).to(dev)
    img_sz = int((getattr(prof_model, "meta", {}) or {}).get("min_size", 640))
    hw_profile = safe_measure_latency_fps(prof_model, image_size=img_sz, device=str(dev), warmup=20, repeats=100)
    del prof_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    figures = generate_study_plots(
        model_name=model_name,
        optuna_trials_csv=Path(f"reports/tables/hyperparameter_study/{model_name}_optuna_trials.csv"),
        figures_dir=Path(f"reports/figures/hyperparameter_study/{model_name}"),
    )

    valid_m5095 = [float(r["best_val_map_50_95"]) for r in confirm_records if r.get("status") == "COMPLETE" and not is_missing_metric(r.get("best_val_map_50_95"))]
    mean_v = round(float(np.mean(valid_m5095)), 6) if valid_m5095 else "NA"
    std_v = round(float(np.std(valid_m5095, ddof=1)) if len(valid_m5095) > 1 else 0.0, 6) if valid_m5095 else "NA"

    best_yaml_data = copy.deepcopy(baseline_cfg)
    best_yaml_data.setdefault("train", {}).update({
        "optimizer": str(best_params["optimizer"]).lower(),
        "lr": float(best_params["learning_rate"]),
        "weight_decay": float(best_params["weight_decay"]),
        "batch_size": int(best_params["batch_size"]),
        "max_epochs": int((baseline_cfg.get("train") or {}).get("max_epochs", 50)),
    })
    best_yaml_data["selection_metadata"] = sanitize_for_yaml({
        "selected_at": datetime.now().isoformat(timespec="seconds"),
        "model": model_name,
        "best_trial_number": int(best_trial.number),
        "best_trial_experiment_id": best_trial.user_attrs.get("experiment_id", ""),
        "best_fold1_val_map_50_95": round(float(best_trial.value), 6),
        "development_only": True,
        "test_set_used": False,
        "confirmation_3fold_dev": {
            "val_map_50_95": {"mean": mean_v, "std": std_v},
            "per_fold": confirm_records,
        },
        "model_profile": hw_profile,
        "generated_figures": figures,
    })

    best_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(best_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(best_yaml_data, f, allow_unicode=True, sort_keys=False)

    print(f"[TUNING COMPLETE] Best YAML: {best_yaml_path} | 3-Fold Val mAP@50:95 = {mean_v} ± {std_v}")
    return best_yaml_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared Optuna Runner")
    parser.add_argument("--model", choices=["faster_rcnn", "yolov3", "ssd300", "detr"], default="faster_rcnn")
    parser.add_argument("--stage", choices=["all", "baseline", "screening", "optuna", "confirm"], default="all")
    parser.add_argument("--common-config", default="configs/common/default.yaml")
    parser.add_argument("--baseline-config", default=None)
    parser.add_argument("--search-config", default=None)
    parser.add_argument("--best-config", default=None)
    parser.add_argument("--screening-epochs", type=int, default=5)
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    args = parser.parse_args()

    hooks = _resolve_model_hooks(args.model)
    common_cfg = _load_yaml(args.common_config)
    baseline_cfg = _load_yaml(args.baseline_config or hooks["default_baseline_cfg"])
    search_cfg = _load_yaml(args.search_config or hooks["default_search_cfg"])
    best_yaml_path = Path(args.best_config or hooks["default_best_cfg"])

    if args.max_trials is not None:
        search_cfg.setdefault("experiment", {})["max_trials"] = int(args.max_trials)
    if args.max_epochs is not None:
        search_cfg.setdefault("search_budget", {})["max_epochs_per_trial"] = int(args.max_epochs)

    if args.stage in ("all", "baseline"):
        run_smoke_baseline(
            model_name=args.model, build_model_fn=hooks["build_model_fn"],
            optimizer_builder_fn=hooks["optimizer_builder_fn"], common_cfg=common_cfg,
            baseline_cfg=baseline_cfg, device=args.device, num_workers=args.num_workers, wandb_mode=args.wandb_mode,
        )

    if args.stage in ("all", "screening"):
        candidates = hooks["screening_candidates_fn"](baseline_cfg)
        run_single_factor_screening(
            model_name=args.model, build_model_fn=hooks["build_model_fn"],
            optimizer_builder_fn=hooks["optimizer_builder_fn"], candidates=candidates,
            common_cfg=common_cfg, baseline_cfg=baseline_cfg, search_cfg=search_cfg,
            screening_epochs=args.screening_epochs, device=args.device, num_workers=args.num_workers, wandb_mode=args.wandb_mode,
        )

    study: Optional[optuna.Study] = None
    if args.stage in ("all", "optuna", "confirm"):
        study = run_study(
            model_name=args.model, common_cfg=common_cfg, base_model_cfg=baseline_cfg, search_cfg=search_cfg,
            build_model_fn=hooks["build_model_fn"], suggest_params_fn=hooks["suggest_params_fn"],
            optimizer_builder_fn=hooks["optimizer_builder_fn"], device=args.device,
            num_workers=num_workers if (num_workers := args.num_workers) else 2, wandb_mode=args.wandb_mode,
        )

    if args.stage in ("all", "confirm") and study is not None:
        confirm_best_and_export_config(
            model_name=args.model, study=study, build_model_fn=hooks["build_model_fn"],
            optimizer_builder_fn=hooks["optimizer_builder_fn"], common_cfg=common_cfg,
            baseline_cfg=baseline_cfg, search_cfg=search_cfg, best_yaml_path=best_yaml_path,
            device=args.device, num_workers=args.num_workers, wandb_mode=args.wandb_mode,
        )


if __name__ == "__main__":
    main()

"""
Mâu thuẫn merge nhánh Nghi và Tiến, tạm bê nhánh Tiến qua đây
"""Optuna study runner. Owner: Tien; each model owner supplies objective.

Ví dụ (theo configs/searches/<model>_search.yaml):
    sampler = optuna.samplers.TPESampler(seed=42)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
    study = run_study(objective, "detr_optuna", storage="sqlite:///detr_optuna.db", n_trials=20,
                      sampler=sampler, pruner=pruner, timeout=120 * 60)
Study được lưu trong storage nên chạy lại cùng study_name sẽ nối tiếp các trial cũ (load_if_exists).
"""


def run_study(objective, study_name, storage=None, n_trials=20, direction="maximize",
              sampler=None, pruner=None, timeout=None, catch=(), callbacks=None):
    """Create/resume an Optuna study and execute bounded trials.

    timeout: giây; catch: lỗi được ghi là trial FAIL rồi chạy tiếp (vd. CUDA OOM);
    callbacks: gọi sau mỗi trial (vd. sao lưu file study lên Drive).
    """
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError("Install optuna to run hyperparameter search") from exc
    study = optuna.create_study(study_name=study_name, storage=storage, direction=direction,
                                load_if_exists=True, sampler=sampler, pruner=pruner)
    if n_trials > 0:
        study.optimize(objective, n_trials=n_trials, timeout=timeout, catch=tuple(catch),
                       callbacks=callbacks)
    return study

"""
