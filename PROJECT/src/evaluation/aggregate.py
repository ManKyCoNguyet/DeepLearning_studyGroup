"""T07 — Aggregate fold metrics. Owner: Tien."""
from collections import defaultdict
import statistics

def aggregate_folds(rows, metric_columns=None, group_by=("model",)):
    """Return mean and sample std for metrics grouped by model (and optional keys).

    Args:
        rows: iterable of flat dictionaries, one row per fold/run.
        metric_columns: numeric metric names; defaults to common detection metrics.
        group_by: grouping key tuple.
    Returns:
        list of dictionaries with <metric>_mean and <metric>_std.
    """
    rows = list(rows)
    metric_columns = metric_columns or ["map_50", "map_50_95", "precision", "recall", "latency_ms_per_image", "fps"]
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k) for k in group_by)].append(row)
    result = []
    for keys, group in groups.items():
        item = dict(zip(group_by, keys))
        for metric in metric_columns:
            vals = [float(r[metric]) for r in group if r.get(metric) not in (None, "", "NA")]
            item[metric + "_mean"] = statistics.mean(vals) if vals else None
            item[metric + "_std"] = statistics.stdev(vals) if len(vals) > 1 else (0.0 if vals else None)
        item["n_runs"] = len(group)
        result.append(item)
    return result

def compare_models(aggregated_rows, primary_metric="map_50_95"):
    """Sort model summaries by a Development metric, highest first."""
    return sorted(aggregated_rows,
                  key=lambda r: r.get(primary_metric + "_mean") is not None and r.get(primary_metric + "_mean"),
                  reverse=True)

def plot_tradeoff(*args, **kwargs):
    """Plotting is delegated to visualization.tradeoff_plots; see that module."""
    from src.visualization.tradeoff_plots import plot_tradeoff as _plot
    return _plot(*args, **kwargs)
