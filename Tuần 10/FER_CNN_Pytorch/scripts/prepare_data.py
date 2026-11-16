
"""
D01 + D03 - FER2013 Data Validation and EDA

Input:
    data/raw/fer2013.csv

Outputs:
    data/processed/fer2013_manifest.csv
    data/processed/data_validation_summary.json
    data/processed/EDA_sample_image_sources.csv

    figures/EDA_class_distribution_by_split.png
    figures/EDA_class_distribution_overall.png
    figures/EDA_sample_images_by_class.png

Run:
    python scripts/prepare_data.py

Or:
    python scripts/prepare_data.py --input data/raw/fer2013.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CONSTANTS
# ============================================================

LABEL_MAPPING = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

EXPECTED_SPLITS = ["Training", "PublicTest", "PrivateTest"]
REQUIRED_COLUMNS = ["emotion", "pixels", "Usage"]
EXPECTED_PIXEL_COUNT = 48 * 48
RANDOM_SEED = 42


# ============================================================
# 1. DATA VALIDATION - D01
# ============================================================

def sha256_file(path: Path) -> str:
    """Tính mã SHA-256 của file dữ liệu nguồn.

    Args:
        path (Path): Đường dẫn đến file cần tính mã băm.

    Returns:
        str: Mã SHA-256 dạng hexadecimal.
    """
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def inspect_pixel_string(value) -> tuple[int, bool, str | None, int | None, int | None]:
    """Kiểm tra tính hợp lệ của chuỗi pixel của một ảnh FER2013.

    Kiểm tra lần lượt số lượng pixel (2304), kiểu số nguyên và
    miền giá trị [0, 255].

    Args:
        value: Chuỗi pixel lấy từ cột ``pixels``.

    Returns:
        tuple: Gồm số pixel, trạng thái hợp lệ, mã lỗi (nếu có),
        giá trị pixel nhỏ nhất và lớn nhất.
    """

    if pd.isna(value):
        return 0, False, "pixels_missing", None, None

    tokens = str(value).split()
    count = len(tokens)

    if count != EXPECTED_PIXEL_COUNT:
        return count, False, "pixel_count_not_2304", None, None

    try:
        values = [int(token) for token in tokens]
    except ValueError:
        return count, False, "pixels_contains_non_integer", None, None

    min_value = min(values)
    max_value = max(values)

    if min_value < 0 or max_value > 255:
        return (
            count,
            False,
            "pixel_value_out_of_range_0_255",
            min_value,
            max_value,
        )

    return count, True, None, min_value, max_value


def build_manifest(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Tạo manifest với một bản ghi tương ứng mỗi dòng CSV nguồn.

    Hàm kiểm tra nhãn cảm xúc, split gốc và chuỗi pixel. Các dòng
    không hợp lệ vẫn được giữ trong manifest kèm thông tin lỗi;
    không tự động loại bỏ hoặc thay đổi dữ liệu.

    Args:
        df (pd.DataFrame): Dữ liệu FER2013 đọc từ CSV.

    Returns:
        tuple[pd.DataFrame, dict]: Manifest và thống kê kiểm định,
        bao gồm số dòng hợp lệ/không hợp lệ và các lỗi phát hiện.
    """

    records = []

    for row_number, row in enumerate(df.to_dict(orient="records"), start=2):
        errors = []

        # Validate emotion label
        raw_label = row.get("emotion")
        label = None

        if pd.isna(raw_label):
            errors.append("emotion_missing")
        else:
            try:
                numeric_label = float(raw_label)

                if not numeric_label.is_integer():
                    errors.append("emotion_not_integer")
                else:
                    label = int(numeric_label)

                    if label not in LABEL_MAPPING:
                        errors.append("emotion_out_of_range_0_6")

            except (TypeError, ValueError):
                errors.append("emotion_not_numeric")

        # Validate original split
        raw_usage = row.get("Usage")

        if pd.isna(raw_usage) or str(raw_usage).strip() == "":
            usage = None
            errors.append("Usage_missing")
        else:
            usage = str(raw_usage).strip()

            if usage not in EXPECTED_SPLITS:
                errors.append("Usage_not_in_contract_splits")

        # Validate pixels
        pixel_count, pixels_ok, pixel_error, pixel_min, pixel_max = (
            inspect_pixel_string(row.get("pixels"))
        )

        if pixel_error:
            errors.append(pixel_error)

        records.append({
            "source_row": row_number,
            "emotion": label,
            "emotion_name": LABEL_MAPPING.get(label),
            "Usage": usage,
            "pixel_count": pixel_count,
            "pixel_min": pixel_min,
            "pixel_max": pixel_max,
            "is_valid": len(errors) == 0,
            "validation_errors": ";".join(errors),
        })

    manifest = pd.DataFrame(records)

    # Count validation errors
    error_counts = {}

    for error_string in manifest.loc[
        ~manifest["is_valid"], "validation_errors"
    ]:
        for error in filter(None, error_string.split(";")):
            error_counts[error] = error_counts.get(error, 0) + 1

    # D01: Validation summary only
    validation = {
        "total_rows": int(len(df)),
        "valid_rows": int(manifest["is_valid"].sum()),
        "invalid_rows": int((~manifest["is_valid"]).sum()),

        "required_columns_present": True,

        "missing_values": {
            column: int(df[column].isna().sum())
            for column in REQUIRED_COLUMNS
        },

        "unexpected_split_values": sorted(
            str(value)
            for value in manifest.loc[
                ~manifest["Usage"].isin(EXPECTED_SPLITS), "Usage"
            ].dropna().unique()
        ),

        "pixel_count_distribution": {
            str(key): int(value)
            for key, value in manifest[
                "pixel_count"
            ].value_counts(dropna=False).items()
        },

        "invalid_error_counts": error_counts,
    }

    return manifest, validation


# ============================================================
# 2. EXPLORATORY DATA ANALYSIS - D03
# ============================================================

def build_eda_summary(manifest: pd.DataFrame) -> dict:
    """Tính thống kê EDA trên các bản ghi hợp lệ trong manifest.

    Thống kê bao gồm số lượng/tỷ lệ từng lớp trên toàn bộ dữ liệu,
    phân bố theo split gốc và tỷ lệ mất cân bằng giữa lớp lớn nhất
    với lớp nhỏ nhất có dữ liệu. Không thực hiện resampling.

    Args:
        manifest (pd.DataFrame): Manifest được tạo bởi build_manifest().

    Returns:
        dict: Các thống kê EDA, gồm split_totals, class_distribution
        và class_imbalance.
    """

    # Only use valid records for EDA
    valid = manifest.loc[manifest["is_valid"]]

    # Overall class counts
    overall = (
        valid["emotion"]
        .value_counts()
        .reindex(list(LABEL_MAPPING), fill_value=0)
    )

    total = int(overall.sum())

    # Class counts by original split
    split_counts = (
        valid.groupby(["Usage", "emotion"])
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=EXPECTED_SPLITS,
            columns=list(LABEL_MAPPING),
            fill_value=0,
        )
    )

    # Overall distribution
    overall_counts = {
        str(label): int(overall[label])
        for label in LABEL_MAPPING
    }

    overall_percentages = {
        str(label): round(
            float(overall[label] / total * 100), 4
        ) if total else 0.0
        for label in LABEL_MAPPING
    }

    # Distribution by split
    by_split = {}
    split_totals = {}

    for split in EXPECTED_SPLITS:
        split_total = int(split_counts.loc[split].sum())
        split_totals[split] = split_total

        by_split[split] = {
            "counts": {
                str(label): int(split_counts.loc[split, label])
                for label in LABEL_MAPPING
            },

            "percentages": {
                str(label): round(
                    float(
                        split_counts.loc[split, label]
                        / split_total * 100
                    ), 4
                ) if split_total else 0.0
                for label in LABEL_MAPPING
            },
        }

    # Class imbalance
    nonzero = overall[overall > 0]

    if len(nonzero):
        majority_id = int(nonzero.idxmax())
        minority_id = int(nonzero.idxmin())

        imbalance_ratio = round(
            float(nonzero.max() / nonzero.min()), 4
        )
    else:
        majority_id = None
        minority_id = None
        imbalance_ratio = None

    return {
        "valid_images_analyzed": total,

        "split_totals": split_totals,

        "class_distribution": {
            "overall": {
                "counts": overall_counts,
                "percentages": overall_percentages,
            },

            "by_split": by_split,
        },

        "class_imbalance": {
            "majority_class": (
                {
                    "id": majority_id,
                    "name": LABEL_MAPPING[majority_id],
                } if majority_id is not None else None
            ),

            "minority_class": (
                {
                    "id": minority_id,
                    "name": LABEL_MAPPING[minority_id],
                } if minority_id is not None else None
            ),

            "majority_to_minority_ratio": imbalance_ratio,

            "note": (
                "Ratio of the largest to smallest non-empty class. "
                "Descriptive only; no automatic resampling is applied."
            ),
        },
    }


# ============================================================
# 3. DATA VISUALIZATION - D01 + D03
# ============================================================

def make_distribution_figure(
    manifest: pd.DataFrame,
    output_path: Path,
) -> None:
    """Vẽ biểu đồ số lượng ảnh theo lớp trên từng split gốc.

    Chỉ sử dụng các dòng hợp lệ và giữ nguyên thứ tự split trong
    EXPECTED_SPLITS.

    Args:
        manifest (pd.DataFrame): Manifest chứa nhãn, split và trạng thái.
        output_path (Path): Đường dẫn lưu biểu đồ PNG.

    Returns:
        None
    """

    valid = manifest.loc[
        manifest["is_valid"]
        & manifest["Usage"].isin(EXPECTED_SPLITS)
    ]

    counts = (
        valid.groupby(["Usage", "emotion"])
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=EXPECTED_SPLITS,
            columns=list(LABEL_MAPPING),
            fill_value=0,
        )
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    counts.plot(kind="bar", ax=ax)

    ax.set_title("FER2013 class distribution by original split")
    ax.set_xlabel("Original split (Usage)")
    ax.set_ylabel("Number of images")
    ax.set_xticklabels(EXPECTED_SPLITS, rotation=0)

    ax.legend(
        [
            f"{label}: {LABEL_MAPPING[label]}"
            for label in LABEL_MAPPING
        ],
        title="Emotion label",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_overall_distribution_figure(
    eda: dict,
    output_path: Path,
) -> None:
    """Vẽ biểu đồ phân bố tổng thể của bảy lớp cảm xúc.

    Args:
        eda (dict): Kết quả thống kê từ build_eda_summary().
        output_path (Path): Đường dẫn lưu biểu đồ PNG.

    Returns:
        None
    """

    counts = eda["class_distribution"]["overall"]["counts"]

    labels = list(LABEL_MAPPING.values())
    values = [counts[str(i)] for i in LABEL_MAPPING]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(labels, values)

    ax.set_title("FER2013 overall class distribution")
    ax.set_xlabel("Emotion class")
    ax.set_ylabel("Number of images")

    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, padding=3, fontsize=8)

    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_sample_images_figure(
    df: pd.DataFrame,
    manifest: pd.DataFrame,
    output_path: Path,
    sources_path: Path,
) -> None:
    """Vẽ một ảnh mẫu đại diện cho mỗi lớp từ split Training.

    Việc chọn mẫu có tính tái lập nhờ RANDOM_SEED. Chỉ chọn các dòng
    hợp lệ; đồng thời lưu số dòng nguồn để truy xuất ảnh đã chọn.

    Args:
        df (pd.DataFrame): DataFrame FER2013 gốc.
        manifest (pd.DataFrame): Manifest sau bước kiểm định.
        output_path (Path): Đường dẫn lưu hình ảnh mẫu.
        sources_path (Path): Đường dẫn lưu CSV ghi lại nguồn ảnh.

    Returns:
        None
    """

    training = manifest.loc[
        manifest["is_valid"]
        & (manifest["Usage"] == "Training")
    ]

    rng = np.random.default_rng(RANDOM_SEED)

    fig, axes = plt.subplots(1, 7, figsize=(15, 3))
    samples = []

    for label, ax in zip(LABEL_MAPPING, axes):
        candidates = training.loc[
            training["emotion"] == label
        ]

        if candidates.empty:
            ax.set_title(LABEL_MAPPING[label])
            ax.axis("off")
            continue

        selected = candidates.iloc[
            int(rng.integers(0, len(candidates)))
        ]

        source_row = int(selected["source_row"])
        source_index = source_row - 2

        pixels = np.fromstring(
            str(df.iloc[source_index]["pixels"]),
            sep=" ",
            dtype=np.float32,
        )

        image = pixels.reshape(48, 48)

        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(LABEL_MAPPING[label])
        ax.axis("off")

        samples.append({
            "emotion_id": label,
            "emotion_name": LABEL_MAPPING[label],
            "source_row": source_row,
            "Usage": "Training",
        })

    fig.suptitle("FER2013 sample images by emotion (Training)")
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(samples).to_csv(
        sources_path,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 4. MAIN PIPELINE - D01 + D03
# ============================================================

def run_audit(input_path: Path, project_root: Path) -> dict:
    """Thực thi toàn bộ quy trình kiểm định dữ liệu và EDA FER2013.

    Quy trình đọc CSV, kiểm tra schema, tạo manifest, tính thống kê
    EDA, xuất các biểu đồ và lưu báo cáo JSON tổng hợp.

    Args:
        input_path (Path): Đường dẫn đến file FER2013 CSV.
        project_root (Path): Thư mục gốc của dự án, dùng để xác định
            vị trí lưu các sản phẩm đầu ra.

    Returns:
        dict: Báo cáo tổng hợp gồm validation, eda, source, contract
        và outputs.

    Raises:
        FileNotFoundError: Nếu không tìm thấy file CSV.
        ValueError: Nếu CSV thiếu các cột bắt buộc.
    """

    if not input_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy CSV: {input_path}\n"
            "Hãy đặt FER2013 CSV tại data/raw/fer2013.csv."
        )

    df = pd.read_csv(input_path)

    # Check required columns
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "CSV thiếu cột bắt buộc: "
            + ", ".join(missing_columns)
            + f". Các cột hiện có: {list(df.columns)}"
        )

    # D01: Validation
    manifest, validation = build_manifest(df)

    # D03: EDA
    eda = build_eda_summary(manifest)

    # Output directories
    processed_dir = project_root / "data" / "processed"
    figures_dir = project_root / "figures"

    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Output paths
    manifest_path = processed_dir / "fer2013_manifest.csv"
    summary_path = processed_dir / "data_validation_summary.json"

    split_figure_path = (
        figures_dir / "EDA_class_distribution_by_split.png"
    )

    overall_figure_path = (
        figures_dir / "EDA_class_distribution_overall.png"
    )

    samples_figure_path = (
        figures_dir / "EDA_sample_images_by_class.png"
    )

    sample_sources_path = (
        processed_dir / "EDA_sample_image_sources.csv"
    )

    # Save manifest
    manifest.to_csv(
        manifest_path,
        index=False,
        encoding="utf-8",
    )

    # Generate figures
    make_distribution_figure(
        manifest,
        split_figure_path,
    )

    make_overall_distribution_figure(
        eda,
        overall_figure_path,
    )

    make_sample_images_figure(
        df,
        manifest,
        samples_figure_path,
        sample_sources_path,
    )

    # Source information
    try:
        source_file = str(
            input_path.resolve().relative_to(project_root.resolve())
        )
    except ValueError:
        source_file = str(input_path.resolve())

    # Final JSON: no duplicated validation and EDA statistics
    summary = {
        "validation": validation,

        "eda": eda,

        "source": {
            "file": source_file,
            "sha256": sha256_file(input_path),
            "generated_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        },

        "contract": {
            "label_mapping": {
                str(k): v for k, v in LABEL_MAPPING.items()
            },

            "image_shape": [48, 48],
            "expected_pixel_count": EXPECTED_PIXEL_COUNT,
            "original_splits": EXPECTED_SPLITS,

            "split_policy": (
                "Preserve Usage exactly; do not reshuffle or merge."
            ),

            "eda_sample_policy": (
                "One reproducible sample per class "
                "from valid Training rows only."
            ),
        },

        "outputs": {
            "manifest": str(
                manifest_path.relative_to(project_root)
            ),

            "summary": str(
                summary_path.relative_to(project_root)
            ),

            "class_distribution_by_split": str(
                split_figure_path.relative_to(project_root)
            ),

            "class_distribution_overall": str(
                overall_figure_path.relative_to(project_root)
            ),

            "sample_images_by_class": str(
                samples_figure_path.relative_to(project_root)
            ),

            "sample_image_sources": str(
                sample_sources_path.relative_to(project_root)
            ),
        },
    }

    # Save JSON
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Print execution summary
    print(json.dumps({
        "total_rows": validation["total_rows"],
        "valid_rows": validation["valid_rows"],
        "invalid_rows": validation["invalid_rows"],
        "split_totals": eda["split_totals"],
        "majority_class": eda["class_imbalance"]["majority_class"],
        "minority_class": eda["class_imbalance"]["minority_class"],
        "imbalance_ratio": eda["class_imbalance"][
            "majority_to_minority_ratio"
        ],
        "manifest": str(manifest_path),
        "summary": str(summary_path),
    }, ensure_ascii=False, indent=2))

    return summary


# ============================================================
# 5. ENTRY POINT
# ============================================================

def main() -> None:
    """Đọc tham số dòng lệnh và khởi chạy quy trình kiểm định/EDA.

    Hỗ trợ tùy chỉnh đường dẫn CSV đầu vào và thư mục gốc dự án
    thông qua các tham số --input và --project-root.
    """
    parser = argparse.ArgumentParser(
        description="D01 + D03: FER2013 validation and EDA."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/fer2013.csv"),
        help="Path to FER2013 CSV.",
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Project root directory.",
    )

    args = parser.parse_args()

    project_root = args.project_root.resolve()

    input_path = args.input

    if not input_path.is_absolute():
        input_path = (project_root / input_path).resolve()

    run_audit(input_path, project_root)


if __name__ == "__main__":
    main()
