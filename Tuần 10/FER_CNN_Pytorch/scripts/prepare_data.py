"""Kiểm tra FER2013 CSV, tạo manifest và biểu đồ phân phối."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from src.data.dataset import load_fer2013_dataframe, validate_fer2013

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/fer2013.csv")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args()
    df = load_fer2013_dataframe(args.input)
    stats = validate_fer2013(df)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.figures); fig_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.DataFrame({
        "row_index": range(len(df)), "usage": df["Usage"],
        "label": df["emotion"],
        "pixel_count": df["pixels"].astype(str).str.split().str.len(),
        "image_shape": "1x48x48"
    })
    manifest.to_csv(out / "fer2013_manifest.csv", index=False)
    pd.Series(stats).to_json(out / "data_validation_summary.json", force_ascii=False, indent=2)
    # Biểu đồ số mẫu theo nhãn và split.
    counts = df.groupby(["Usage", "emotion"]).size().unstack(fill_value=0)
    ax = counts.plot(kind="bar", figsize=(11, 5))
    ax.set_title("FER2013 – number of images by split and emotion")
    ax.set_xlabel("Original split"); ax.set_ylabel("Number of images")
    ax.legend(title="Label ID", ncol=7)
    fig = ax.get_figure(); fig.tight_layout()
    fig.savefig(fig_dir / "EDA_class_distribution_by_split.png", dpi=180)
    plt.close(fig)
    print(stats)

if __name__ == "__main__":
    main()
