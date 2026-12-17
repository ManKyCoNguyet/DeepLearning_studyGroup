"""RQ1 trade-off plots. Owner: Tien."""
def plot_tradeoff(rows, x="latency_ms_per_image", y="map_50_95",
                  output_path=None, label="model"):
    """Create a latency-vs-quality scatter plot from aggregated Development rows.

    Matplotlib is imported lazily. Test results must not be used for model choice.
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    for row in rows:
        ax.scatter(row[x], row[y])
        ax.annotate(str(row.get(label, "")), (row[x], row[y]))
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(True, alpha=0.3)
    if output_path:
        fig.savefig(output_path, bbox_inches="tight", dpi=160)
    return fig, ax
