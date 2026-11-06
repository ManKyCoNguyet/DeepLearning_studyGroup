"""Đọc cấu hình YAML dùng chung cho pipeline.

Ví dụ:
    config = load_yaml("configs/baselines/yolov3.yaml")
    print(config["training"]["learning_rate"])

TODO:
    Có thể bổ sung kiểm tra schema và cơ chế kế thừa cấu hình sau khi cấu trúc
    YAML được nhóm chốt.
"""
from pathlib import Path
import yaml

def load_yaml(path: str | Path) -> dict:
    """Đọc file YAML và trả về dictionary."""
    with Path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}
