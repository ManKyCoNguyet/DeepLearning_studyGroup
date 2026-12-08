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
