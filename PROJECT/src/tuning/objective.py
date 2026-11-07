"""Shared Optuna objective factory. Owner: Tien (interface), model owners (config).

The objective is injected with model-specific builders and data loaders.
This prevents a shared module from importing one member's model code.
"""
def make_objective(model_name, build_model, train_and_validate, search_space):
    """Create an Optuna-compatible objective(trial) closure.

    Example:
        objective = make_objective("SSD300", build_ssd300,
            train_validate_callback, suggest_ssd300_params)
        study.optimize(objective, n_trials=10)
    """
    def objective(trial):
        params = search_space(trial)
        model = build_model(params)
        metrics = train_and_validate(model, params, trial)
        score = metrics["val_map_50_95"]
        trial.set_user_attr("model", model_name)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                trial.set_user_attr(key, float(value))
        return float(score)
    return objective
