"""T08/Test protocol entry point. Owner: Tien.

Only call after model, checkpoint, config and thresholds are frozen.
"""
def evaluate_locked_test(model, test_loader, evaluator, device, lock_record):
    """Evaluate a locked model once and return evaluator output.

    `lock_record` must contain model, checkpoint_path, config_hash,
    threshold, lock_timestamp and approval_reference.
    """
    required = {"model", "checkpoint_path", "config_hash", "threshold",
                "lock_timestamp", "approval_reference"}
    missing = required - set(lock_record or {})
    if missing:
        raise ValueError(f"Test lock record missing: {sorted(missing)}")
    model.eval()
    return evaluator.evaluate(model=model, dataloader=test_loader, device=device)
