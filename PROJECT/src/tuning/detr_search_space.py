"""T05 - DETR-only search space, theo configs/searches/detr_search.yaml. Owner: Tiến.

Lệch yaml: batch_size cố định 4 (yaml: {1, 2, 4}) để Optuna + RQ1 vừa 1 phiên Kaggle 12 giờ —
batch 2 chậm ~1.3 lần, batch 1 ~1.8 lần. Vẫn khai báo qua trial để best.params có đủ khóa batch_size.
"""


def suggest_detr_params(trial):
    """learning_rate: log [1e-6, 1e-3]; weight_decay, batch_size: categorical; optimizer cố định AdamW."""
    return {"learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-3, log=True),
            "weight_decay": trial.suggest_categorical("weight_decay", [1e-5, 1e-4, 1e-3]),
            "batch_size": trial.suggest_categorical("batch_size", [4]),
            "optimizer": "AdamW"}
