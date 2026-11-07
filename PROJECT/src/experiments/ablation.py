"""Ablation variant runner. Owner: Phuong."""
def run_ablation_variant(name, base_config, overrides, run_fn):
    """Run one explicitly defined ablation without mutating the base config."""
    config = dict(base_config)
    config.update(overrides)
    result = run_fn(config=config, experiment_type="ABLATION", variant=name)
    return {"variant": name, "config": config, "result": result}
