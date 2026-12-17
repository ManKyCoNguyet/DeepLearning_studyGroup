"""P05 - Chốt model RQ2 từ tập Development và khóa protocol ablation (owner: Phương)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def select_model_from_dev(
    rq1_results_path: str | Path = "reports/tables/rq1_results.csv",
    min_fps: float = 15.0,
) -> dict[str, Any]:
    """Xếp hạng và chọn kiến trúc tối ưu dựa hoàn toàn trên Development 3-fold CV.

    Ràng buộc: Tuyệt đối không truy cập hay sử dụng chỉ số từ tập Test.
    """
    path = Path(rq1_results_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy bảng tổng hợp RQ1: {path}")

    df = pd.read_csv(path)

    # Chặn tuyệt đối rò rỉ dữ liệu tập Test
    forbidden_cols = [col for col in df.columns if "test" in col.lower()]
    if forbidden_cols:
        raise ValueError(
            f"Vi phạm quy tắc chống leakage: phát hiện cột tập Test {forbidden_cols}"
        )

    if "fold" in df.columns:
        df = df[df["fold"].astype(str).str.lower() == "mean"].copy()

    # Chuẩn hóa tên cột mAP@50:95 và mAP@50 nếu bảng dùng tiền tố val_
    map5095_col = "val_map_50_95" if "val_map_50_95" in df.columns else "map_50_95"
    map50_col = "val_map_50" if "val_map_50" in df.columns else "map_50"

    candidates = df.copy()
    if "fps" in candidates.columns:
        realtime_candidates = candidates[candidates["fps"] >= min_fps]
        if not realtime_candidates.empty:
            candidates = realtime_candidates

    sort_cols = [c for c in [map5095_col, map50_col, "fps"] if c in candidates.columns]
    candidates = candidates.sort_values(
        by=sort_cols, ascending=[False] * len(sort_cols)
    ).reset_index(drop=True)

    winner = candidates.iloc[0].to_dict()
    model_name = str(winner.get("model", "ssd300"))
    return {
        "selected_model": model_name,
        "metrics_dev": winner,
        "ranking_table": candidates,
    }


def freeze_ablation_protocol(
    base_config_path: str | Path = "configs/selected/ssd300_best.yaml",
    output_dir: str | Path = "configs/ablation",
) -> list[Path]:
    """Đóng băng 3 biến thể độc lập (Full, No Augmentation, Scratch) vào configs/ablation/*.yaml."""
    src_path = Path(base_config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with src_path.open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    # Loại bỏ trường evidence của Optuna để giữ file config chạy gọn sạch
    base_cfg = {k: v for k, v in raw_cfg.items() if k != "evidence"}
    base_cfg["_base_"] = "../baselines/ssd300.yaml"
    base_cfg["status"] = "FROZEN_RQ2_ABLATION"
    base_cfg["experiment"] = {
        "phase": "rq2_ablation",
        "seed": 42,
        "folds": [1, 2, 3],
    }

    variants = {
        "full": {
            "pretrained": "coco",
            "use_augmentation": True,
            "description": "Full: Pretrained COCO weights + Full Data Augmentation",
        },
        "no_augmentation": {
            "pretrained": "coco",
            "use_augmentation": False,
            "description": "No Augmentation: Pretrained COCO weights + Resize & Normalize only",
        },
        "scratch": {
            "pretrained": None,
            "use_augmentation": True,
            "description": "Scratch: Random weight initialization (pretrained=null) + Full Data Augmentation",
        },
    }

    written_paths: list[Path] = []
    for variant_name, spec in variants.items():
        cfg = copy.deepcopy(base_cfg)
        cfg["experiment"]["variant"] = variant_name
        cfg["experiment"]["description"] = spec["description"]
        cfg.setdefault("model", {})["pretrained"] = spec["pretrained"]
        cfg.setdefault("data", {})["use_augmentation"] = spec["use_augmentation"]

        out_file = out_dir / f"ssd300_{variant_name}.yaml"
        with out_file.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        written_paths.append(out_file)

    return written_paths


def select_model(
    rq1_results_path: str | Path = "reports/tables/rq1_results.csv",
    base_config_path: str | Path = "configs/selected/ssd300_best.yaml",
    output_dir: str | Path = "configs/ablation",
) -> dict[str, Any]:
    """Hàm entry-point chuẩn theo API Map của dự án."""
    selection = select_model_from_dev(rq1_results_path=rq1_results_path)
    frozen_files = freeze_ablation_protocol(
        base_config_path=base_config_path,
        output_dir=output_dir,
    )
    selection["frozen_configs"] = [str(p) for p in frozen_files]
    return selection
