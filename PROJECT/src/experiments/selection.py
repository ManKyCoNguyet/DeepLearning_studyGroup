"""Development-only model selection. Owner: Phuong; evidence summarized by Tien."""
def select_model(aggregated_rows, metric="map_50_95_mean"):
    """Select the best Development candidate; never accepts Test metrics."""
    if not aggregated_rows:
        raise ValueError("No Development results supplied")
    if any("test" in str(k).lower() for row in aggregated_rows for k in row):
        raise ValueError("Model selection input must not contain Test metrics")
    valid = [r for r in aggregated_rows if r.get(metric) is not None]
    if not valid:
        raise ValueError(f"No valid values for {metric}")
    return max(valid, key=lambda r: float(r[metric]))
