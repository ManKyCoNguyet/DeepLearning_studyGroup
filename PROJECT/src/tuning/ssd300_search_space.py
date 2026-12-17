"""D02 - Search space SSD300 (owner: Danh). Đọc phạm vi từ configs/searches/ssd300_search.yaml."""
from src.utils.config import load_yaml

SEARCH_CONFIG = "configs/searches/ssd300_search.yaml"


def suggest_ssd300_params(trial, search_space=None):
    """Đề xuất lr, weight_decay, batch_size, optimizer theo mục search_space trong YAML."""
    if search_space is None:
        search_space = load_yaml(SEARCH_CONFIG)["search_space"]
    params = {}
    for name, spec in search_space.items():
        if spec["type"] == "float":
            params[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]),
                                               log=spec.get("log", False))
        elif spec["type"] == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Không hỗ trợ kiểu {spec['type']} cho {name}")
    return params
