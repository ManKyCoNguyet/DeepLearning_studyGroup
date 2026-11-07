"""Shared fold/experiment orchestration entry point. Owner: Phuong.

Model owners supply a model factory and model-specific config. This module
must not import a concrete model, preventing cross-member code conflicts.
"""
def run_experiment(model, train_loader, val_loader, optimizer, device,
                   train_one_epoch, validate_one_epoch, epochs, run_context=None):
    """Run epochs and return history; callbacks are injected to avoid coupling.

    Example:
        history = run_experiment(model, train_loader, val_loader, optimizer,
            device, train_one_epoch, validate_one_epoch, epochs=2)
    """
    history = []
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = validate_one_epoch(model, val_loader, device)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        if run_context and hasattr(run_context, "log"):
            run_context.log({"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()},
                             **{f"val_{k}": v for k, v in val_metrics.items()}})
    return history
