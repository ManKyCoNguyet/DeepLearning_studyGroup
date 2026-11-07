"""D01/D02 — SSD300-only search space. Owner: Danh.

Keep model-specific search code in this file to avoid Git conflicts with
other members' search-space implementations.
"""
def suggest_ssd300_params(trial):
    """Suggest SSD300 hyperparameters; adjust ranges only with rationale."""
    return {"learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [4, 8, 16])}
