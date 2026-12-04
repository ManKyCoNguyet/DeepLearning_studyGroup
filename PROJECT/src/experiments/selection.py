from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml


def select_model_from_dev(
    rq1_results_path: str | Path = "reports/tables/rq1_results.csv",
    min_fps: float = 15.0,
) -> Dict[str, Any]:
    """
    Xếp hạng và chọn mô hình tối ưu từ kết quả 3-fold Development CV (RQ1).
    Tuyệt đối không đọc hay sử dụng chỉ số tập Test.
    """
    df = pd.read_csv(rq1_results_path)

    # Lọc các cột Development hợp lệ (loại bỏ mọi cột liên quan đến test nếu lỡ tồn tại)
    forbidden_cols = [c for c in df.columns if "test" in c.lower()]
    if forbidden_cols:
        raise ValueError(f"Vi phạm quy tắc chống leakage: phát hiện cột Test {forbidden_cols}")

    # Xếp hạng theo mAP@50:95 (Dev Val), ưu tiên mô hình đạt ngưỡng tốc độ thực tế
    candidates = df[df["fps"] >= min_fps].copy()
    if candidates.empty:
        candidates = df.copy()

    candidates = candidates.sort_values(
        by=["map_50_95", "map_50", "fps"], ascending=[False, False, False]
    ).reset_index(drop=True)

    winner = candidates.iloc[0].to_dict()
    return {
        "selected_model": str(winner["model"]),
        "metrics_dev": winner,
        "ranking_table": candidates,
    }


def freeze_ablation_protocol(
    base_config_path: str | Path = "configs/selected/ssd300_best.yaml",
    output_dir: str | Path = "configs/ablation",
    protocol_md_path: str | Path = "reports/rq2_protocol.md",
    selection_result: Optional[Dict[str, Any]] = None,
) -> List[Path]:
    """
    Đóng băng siêu tham số, seed, splits và xuất 3 file config độc lập
    cho RQ2 Ablation Study: full, no_augmentation, scratch.
    """
    base_cfg_path = Path(base_config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with base_cfg_path.open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    # Cố định seed và protocol chung cho cả 3 biến thể
    base_cfg.setdefault("experiment", {})
    base_cfg["experiment"]["phase"] = "rq2_ablation"
    base_cfg["experiment"]["seed"] = base_cfg.get("experiment", {}).get("seed", 42)
    base_cfg["experiment"]["folds"] = [1, 2, 3]
    base_cfg["experiment"]["eval_partition"] = "val"  # Khóa chỉ đánh giá trên Dev Val

    variants = {
        "full": {
            "pretrained": True,
            "augmentation_enabled": True,
            "desc": "Cấu hình đầy đủ (Pretrained backbone + Full Data Augmentation)",
        },
        "no_augmentation": {
            "pretrained": True,
            "augmentation_enabled": False,
            "desc": "Tắt toàn bộ Data Augmentation hình học/màu sắc (chỉ giữ Resize + Normalize)",
        },
        "scratch": {
            "pretrained": False,
            "augmentation_enabled": True,
            "desc": "Huấn luyện từ đầu (Pretrained=False, khởi tạo ngẫu nhiên + Full Data Augmentation)",
        },
    }

    written_files: List[Path] = []
    for variant_name, spec in variants.items():
        cfg = copy.deepcopy(base_cfg)
        cfg["experiment"]["variant"] = variant_name
        cfg["experiment"]["description"] = spec["desc"]

        cfg.setdefault("model", {})
        cfg["model"]["pretrained"] = spec["pretrained"]
        cfg["model"]["pretrained_backbone"] = spec["pretrained"]

        cfg.setdefault("data", {})
        cfg["data"].setdefault("augmentation", {})
        cfg["data"]["augmentation"]["enabled"] = spec["augmentation_enabled"]

        out_file = out_dir / f"ssd300_{variant_name}.yaml"
        with out_file.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        written_files.append(out_file)

    return written_files


def select_model(
    rq1_results_path: str | Path = "reports/tables/rq1_results.csv",
    base_config_path: str | Path = "configs/selected/ssd300_best.yaml",
) -> Dict[str, Any]:
    """Hàm entry-point theo đúng contract của 5. API & FILE MAP."""
    res = select_model_from_dev(rq1_results_path=rq1_results_path)
    cfg_paths = freeze_ablation_protocol(
        base_config_path=base_config_path,
        selection_result=res,
    )
    res["frozen_configs"] = [str(p) for p in cfg_paths]
    return res
