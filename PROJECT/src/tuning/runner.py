"""Optuna study runner. Owner: Tien; each model owner supplies objective."""
def run_study(objective, study_name, storage=None, n_trials=20, direction="maximize"):
    """Create/resume an Optuna study and execute bounded trials."""
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError("Install optuna to run hyperparameter search") from exc
    study = optuna.create_study(study_name=study_name, storage=storage,
                                direction=direction, load_if_exists=True)
    study.optimize(objective, n_trials=n_trials)
    return study
