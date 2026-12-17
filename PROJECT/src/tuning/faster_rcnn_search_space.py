from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import optuna
import torch
import yaml

DEFAULT_BASELINE_CONFIG_PATH = "configs/baselines/faster_rcnn.yaml"
DEFAULT_SEARCH_CONFIG_PATH = "configs/searches/faster_rcnn_search.yaml"
SUPPORTED_OPTIMIZERS = ("SGD", "AdamW")

DEFAULT_LR_BOUNDS: Dict[str, Dict[str, Any]] = {
    "SGD": {"low": 5.0e-4, "high": 1.0e-2, "log": True},
    "AdamW": {"low": 1.0e-5, "high": 1.0e-3, "log": True},
}


def _load_yaml(cfg: Union[dict, str, Path, None], default_path: str) -> Dict[str, Any]:
    if cfg is None:
        cfg = default_path
    if isinstance(cfg, dict):
        return dict(cfg)
    path = Path(cfg)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return dict(yaml.safe_load(f) or {})


def suggest_faster_rcnn_params(
    trial: optuna.Trial,
    search_cfg: Union[dict, str, Path, None] = None,
) -> Dict[str, Any]:
    """Sinh tổ hợp siêu tham số tương thích cho Faster R-CNN."""
    space = _load_yaml(search_cfg, DEFAULT_SEARCH_CONFIG_PATH).get("search_space", {})

    # 1. Optimizer
    opt_spec = space.get("optimizer", {"choices": list(SUPPORTED_OPTIMIZERS)})
    opt_choices = opt_spec if isinstance(opt_spec, (list, tuple)) else opt_spec["choices"]
    raw_opt = str(trial.suggest_categorical("optimizer", list(opt_choices))).strip()
    opt_map = {o.upper(): o for o in SUPPORTED_OPTIMIZERS}
    if raw_opt.upper() not in opt_map:
        raise ValueError(f"Optimizer {raw_opt!r} không hợp lệ. Chỉ hỗ trợ {SUPPORTED_OPTIMIZERS}.")
    optimizer_name = opt_map[raw_opt.upper()]

    # 2. Learning rate tách dải theo optimizer
    by_opt = space.get("learning_rate_by_optimizer") or {}
    lr_spec = by_opt.get(optimizer_name, DEFAULT_LR_BOUNDS[optimizer_name])
    lr_param_name = f"lr_{optimizer_name.lower()}"
    learning_rate = float(
        trial.suggest_float(
            lr_param_name,
            float(lr_spec["low"]),
            float(lr_spec["high"]),
            log=bool(lr_spec.get("log", True)),
        )
    )

    # 3. Weight decay
    wd_spec = space.get("weight_decay", {"choices": [0.0, 1.0e-5, 0.0001, 0.001]})
    if isinstance(wd_spec, (list, tuple)) or "choices" in wd_spec:
        choices = wd_spec if isinstance(wd_spec, (list, tuple)) else wd_spec["choices"]
        weight_decay = float(trial.suggest_categorical("weight_decay", list(choices)))
    else:
        weight_decay = float(
            trial.suggest_float(
                "weight_decay",
                float(wd_spec["low"]),
                float(wd_spec["high"]),
                log=bool(wd_spec.get("log", False)),
            )
        )

    # 4. Batch size
    bs_spec = space.get("batch_size", {"choices": [1, 2, 4]})
    bs_choices = bs_spec if isinstance(bs_spec, (list, tuple)) else bs_spec["choices"]
    batch_size = int(trial.suggest_categorical("batch_size", list(bs_choices)))

    trial.set_user_attr("learning_rate", learning_rate)
    return {
        "optimizer": optimizer_name,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
    }


def extract_canonical_faster_rcnn_params(raw_params: Dict[str, Any]) -> Dict[str, Any]:
    """Chuẩn hóa dict params từ Optuna về schema chung."""
    opt_raw = str(raw_params.get("optimizer", "SGD")).strip().upper()
    opt_name = "AdamW" if opt_raw == "ADAMW" else "SGD"
    lr = raw_params.get("learning_rate") or raw_params.get("lr_sgd") or raw_params.get("lr_adamw") or raw_params.get("lr", 0.005)
    return {
        "optimizer": opt_name,
        "learning_rate": float(lr),
        "weight_decay": float(raw_params.get("weight_decay", 0.0005)),
        "batch_size": int(raw_params.get("batch_size", 4)),
    }


def build_faster_rcnn_optimizer(
    model: torch.nn.Module,
    params: Dict[str, Any],
    model_cfg: Optional[Dict[str, Any]] = None,
) -> torch.optim.Optimizer:
    """Khởi tạo optimizer SGD hoặc AdamW cho Faster R-CNN."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    canon = extract_canonical_faster_rcnn_params(params)
    momentum = float(((model_cfg or {}).get("train") or {}).get("momentum", 0.9))

    if canon["optimizer"] == "SGD":
        return torch.optim.SGD(trainable_params, lr=canon["learning_rate"], momentum=momentum, weight_decay=canon["weight_decay"])
    return torch.optim.AdamW(trainable_params, lr=canon["learning_rate"], weight_decay=canon["weight_decay"])


def get_faster_rcnn_screening_candidates(
    baseline_cfg: Union[dict, str, Path, None] = None,
) -> List[Dict[str, Any]]:
    """Danh sách biến thể khảo sát đơn yếu tố (OFAT - Stage 2) từ baseline YAML."""
    train_sec = _load_yaml(baseline_cfg, DEFAULT_BASELINE_CONFIG_PATH).get("train", {})
    base_opt = "AdamW" if str(train_sec.get("optimizer", "SGD")).strip().upper() == "ADAMW" else "SGD"
    base_lr = float(train_sec.get("lr", train_sec.get("learning_rate", 0.005)))
    base_wd = float(train_sec.get("weight_decay", 0.0005))
    base_bs = int(train_sec.get("batch_size", 4))

    base_params = {"optimizer": base_opt, "learning_rate": base_lr, "weight_decay": base_wd, "batch_size": base_bs}
    candidates = [{"factor": "baseline", "variant": "baseline_ref", "changed_param": "none", "params": dict(base_params)}]

    alt_opt = "AdamW" if base_opt == "SGD" else "SGD"
    candidates.append({"factor": "optimizer", "variant": f"opt_{alt_opt}", "changed_param": f"optimizer: {base_opt} -> {alt_opt}", "params": {**base_params, "optimizer": alt_opt}})

    for lr_cand in (0.001, 0.0005):
        if abs(lr_cand - base_lr) > 1e-12:
            candidates.append({"factor": "learning_rate", "variant": f"lr_{lr_cand}", "changed_param": f"learning_rate: {base_lr} -> {lr_cand}", "params": {**base_params, "learning_rate": lr_cand}})

    wd_cand = 0.0001 if abs(base_wd - 0.0001) > 1e-12 else 0.001
    candidates.append({"factor": "weight_decay", "variant": f"wd_{wd_cand}", "changed_param": f"weight_decay: {base_wd} -> {wd_cand}", "params": {**base_params, "weight_decay": wd_cand}})

    bs_cand = 2 if base_bs != 2 else 1
    candidates.append({"factor": "batch_size", "variant": f"bs_{bs_cand}", "changed_param": f"batch_size: {base_bs} -> {bs_cand}", "params": {**base_params, "batch_size": bs_cand}})

    return candidates


suggest_hyperparameters = suggest_faster_rcnn_params