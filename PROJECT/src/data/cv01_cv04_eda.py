"""Phân tích dữ liệu khám phá & thách thức tập dữ liệu (CV-01 đến CV-04).

Bao gồm:
    - CV-01: Phân bố kích thước Bounding Box theo tứ phân vị (Q1 / Q2-Q3 / Q4) & xuất CV10_GT/test_gt.json
    - CV-02: Phân tích chồng lấp (IoU), tỷ lệ khung hình (w/h) và độ tương phản cục bộ dưới nước
    - CV-03: Phân tích độ sáng (HSV-V), chói lóa bề mặt nước, mật độ người & Spatial Heatmap theo video
    - CV-04: Xuất 4 lưới ảnh minh họa 4 nhóm thách thức (6 ảnh/lưới, 300 DPI)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycocotools.coco import COCO

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300

CANDIDATE_ROOTS = [
    Path("/kaggle/input/datasets/monika125/deep-learning-based-drowning-detection/data"),
    Path("/kaggle/input/deep-learning-based-drowning-detection/data"),
    Path("/kaggle/input/datasets/monika125/deep-learning-based-drowning-detection"),
    Path("/kaggle/input/deep-learning-based-drowning-detection"),
]


def find_data_root(custom_root: str | None = None) -> Path:
    if custom_root:
        p = Path(custom_root)
        assert (p / "processed/annotations_coco.json").exists(), f"Không tìm thấy annotations_coco.json tại {p}"
        return p
    root = next((p for p in CANDIDATE_ROOTS if (p / "processed/annotations_coco.json").exists()), None)
    if root is None and Path("/kaggle/input").exists():
        found = list(Path("/kaggle/input").rglob("annotations_coco.json"))
        if found:
            root = found[0].parent.parent
    assert root is not None, f"Không tìm thấy dataset trong /kaggle/input: {os.listdir('/kaggle/input') if Path('/kaggle/input').exists() else 'N/A'}"
    return root


def load_clean_dataset(data_root: Path) -> Tuple[dict, pd.DataFrame, pd.DataFrame, Dict[int, dict], Dict[int, pd.DataFrame]]:
    """Nạp 1.351 ảnh sạch (1.148 Dev + 203 Test) và 1.457 bounding box."""
    with open(data_root / "processed/annotations_coco.json", "r", encoding="utf-8") as f:
        coco_raw = json.load(f)

    cat_id_to_name = {int(c["id"]): c["name"] for c in coco_raw["categories"]}
    dev_train_dir = data_root / "splits/folds/fold_1/train/images"
    dev_val_dir = data_root / "splits/folds/fold_1/valid/images"
    test_dir = data_root / "splits/test/images"

    dev_filenames = {p.name for p in dev_train_dir.glob("*")} | {p.name for p in dev_val_dir.glob("*")}
    test_filenames = {p.name for p in test_dir.glob("*")}

    fname_to_vid: Dict[str, str] = {}
    vmap_path = data_root / "metadata/video_mapping.csv"
    if vmap_path.exists():
        vmap_df = pd.read_csv(vmap_path)
        if {"file_name", "video_id"}.issubset(vmap_df.columns):
            fname_to_vid = {Path(str(r["file_name"])).name: str(r["video_id"]) for _, r in vmap_df.iterrows()}

    img_records, valid_img_ids, img_id_to_info = [], set(), {}
    for img in coco_raw["images"]:
        bname = Path(img["file_name"]).name
        if bname in dev_filenames:
            split_name = "Dev"
            img_path = (dev_train_dir / bname) if (dev_train_dir / bname).exists() else (dev_val_dir / bname)
        elif bname in test_filenames:
            split_name = "Test"
            img_path = test_dir / bname
        else:
            continue

        vid = fname_to_vid.get(bname, bname.split("_mp4")[0].split("_MOV")[0])
        rec = {
            "image_id": int(img["id"]),
            "file_name": bname,
            "split": split_name,
            "video_id": vid,
            "width": int(img.get("width", 640)),
            "height": int(img.get("height", 640)),
            "img_path": str(img_path),
        }
        img_records.append(rec)
        valid_img_ids.add(rec["image_id"])
        img_id_to_info[rec["image_id"]] = rec

    images_df = pd.DataFrame(img_records)

    ann_records = []
    for ann in coco_raw["annotations"]:
        iid = int(ann["image_id"])
        if iid not in valid_img_ids:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        info = img_id_to_info[iid]
        cid = int(ann["category_id"])
        ann_records.append({
            "ann_id": int(ann["id"]),
            "image_id": iid,
            "file_name": info["file_name"],
            "split": info["split"],
            "video_id": info["video_id"],
            "category_id": cid,
            "class_name": cat_id_to_name[cid],
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "area": w * h,
            "aspect_ratio": w / max(h, 1e-6),
            "img_w": info["width"],
            "img_h": info["height"],
        })

    anns_df = pd.DataFrame(ann_records)
    anns_by_img = {int(k): g for k, g in anns_df.groupby("image_id")}
    images_df["num_boxes"] = images_df["image_id"].map(lambda i: len(anns_by_img.get(int(i), [])))

    print(f"Tổng ảnh sạch : {len(images_df)} (Dev={(images_df['split']=='Dev').sum()}, Test={(images_df['split']=='Test').sum()})")
    print(f"Tổng BBox sạch: {len(anns_df)} (Dev={(anns_df['split']=='Dev').sum()}, Test={(anns_df['split']=='Test').sum()})")
    print(f"Số video nguồn: {images_df['video_id'].nunique()}")
    return coco_raw, images_df, anns_df, img_id_to_info, anns_by_img


def resolve_quartile_thresholds(anns_df: pd.DataFrame) -> Tuple[float, float, float, str]:
    """Đọc Q1/Q2/Q3 từ file Excel có sẵn (nếu có) hoặc tính trực tiếp trên toàn tập sạch."""
    excel_candidates = []
    for base in (Path("/kaggle/input"), Path("/kaggle/working")):
        if base.exists():
            excel_candidates.extend(base.rglob("*.xlsx"))

    for xp in excel_candidates:
        try:
            xls = pd.ExcelFile(xp)
            for sheet in xls.sheet_names:
                df_tmp = xls.parse(sheet)
                cols_lower = {str(c).strip().lower(): c for c in df_tmp.columns}
                q1_col = next((orig for low, orig in cols_lower.items() if "q1" in low or "25%" in low), None)
                q3_col = next((orig for low, orig in cols_lower.items() if "q3" in low or "75%" in low), None)
                if q1_col is not None and q3_col is not None:
                    mask_all = df_tmp.apply(lambda r: r.astype(str).str.contains("All|Tất cả", case=False).any(), axis=1)
                    target_row = df_tmp[mask_all].iloc[-1] if mask_all.any() else df_tmp.dropna(subset=[q1_col, q3_col]).iloc[-1]
                    q1_val = float(target_row[q1_col])
                    q3_val = float(target_row[q3_col])
                    q2_col = next((orig for low, orig in cols_lower.items() if "q2" in low or "median" in low or "50%" in low), None)
                    q2_val = float(target_row[q2_col]) if q2_col is not None else float(anns_df["area"].median())
                    return q1_val, q2_val, q3_val, f"Excel: {xp.name} ({sheet})"
        except Exception:
            continue

    q1_val = float(anns_df["area"].quantile(0.25))
    q2_val = float(anns_df["area"].quantile(0.50))
    q3_val = float(anns_df["area"].quantile(0.75))
    return q1_val, q2_val, q3_val, "Tính trực tiếp tứ phân vị trên toàn tập sạch (1.351 ảnh / 1.457 BBox)"


# ==============================================================================
# CV-01: PHÂN BỐ KÍCH THƯỚC THEO TỨ PHÂN VỊ & XUẤT CV10_GT/test_gt.json
# ==============================================================================
def run_cv01(coco_raw: dict, images_df: pd.DataFrame, anns_df: pd.DataFrame, img_id_to_info: Dict[int, dict], out_root: Path) -> Tuple[float, float]:
    q1_val, q2_val, q3_val, src_note = resolve_quartile_thresholds(anns_df)

    def classify_size(area: float) -> str:
        if area < q1_val:
            return "Small (Q1)"
        if area <= q3_val:
            return "Medium (Q2-Q3)"
        return "Large (Q4)"

    anns_df["size_group"] = anns_df["area"].apply(classify_size)
    size_order = ["Small (Q1)", "Medium (Q2-Q3)", "Large (Q4)"]

    print(f"\n[CV-01] Nguồn ngưỡng: {src_note}")
    print(f" - Small  (Q1)   : area < {q1_val:,.2f} px²")
    print(f" - Medium (Q2-Q3): {q1_val:,.2f} <= area <= {q3_val:,.2f} px² (Median = {q2_val:,.2f})")
    print(f" - Large  (Q4)   : area > {q3_val:,.2f} px²")

    # Bảng 1: Các mốc phân vị diện tích
    rows_q = []
    for sp in ["Dev", "Test", "All"]:
        sub_s = anns_df if sp == "All" else anns_df[anns_df["split"] == sp]
        for cls in ["Drowning", "Swimming", "Tất cả"]:
            sub = sub_s if cls == "Tất cả" else sub_s[sub_s["class_name"] == cls]
            rows_q.append({
                "Tập dữ liệu": sp,
                "Lớp": cls,
                "Số BBox": len(sub),
                "Min (px²)": round(float(sub["area"].min()), 1),
                "Q1 - 25% (px²)": round(float(sub["area"].quantile(0.25)), 1),
                "Median Q2 - 50% (px²)": round(float(sub["area"].median()), 1),
                "Mean (px²)": round(float(sub["area"].mean()), 1),
                "Q3 - 75% (px²)": round(float(sub["area"].quantile(0.75)), 1),
                "Max (px²)": round(float(sub["area"].max()), 1),
            })
    pd.DataFrame(rows_q).to_csv(out_root / "tables/cv01_quartile_thresholds.csv", index=False, encoding="utf-8-sig")

    # Bảng 2: Phân bố Small / Medium / Large (CSV & LaTeX)
    col_s = f"Small Q1 (<{q1_val:,.0f})"
    col_m = f"Medium Q2-Q3 ({q1_val:,.0f}-{q3_val:,.0f})"
    col_l = f"Large Q4 (>{q3_val:,.0f})"
    rows_dist = []
    for sp in ["Dev", "Test", "All"]:
        sub_s = anns_df if sp == "All" else anns_df[anns_df["split"] == sp]
        for cls in ["Drowning", "Swimming", "Tất cả"]:
            sub = sub_s if cls == "Tất cả" else sub_s[sub_s["class_name"] == cls]
            tot = max(len(sub), 1)
            cs = int((sub["size_group"] == "Small (Q1)").sum())
            cm = int((sub["size_group"] == "Medium (Q2-Q3)").sum())
            cl = int((sub["size_group"] == "Large (Q4)").sum())
            rows_dist.append({
                "Tập dữ liệu": sp,
                "Lớp": cls,
                "Tổng BBox": len(sub),
                col_s: cs,
                "Small (%)": round(100.0 * cs / tot, 2),
                col_m: cm,
                "Medium (%)": round(100.0 * cm / tot, 2),
                col_l: cl,
                "Large (%)": round(100.0 * cl / tot, 2),
                "Median (px²)": round(float(sub["area"].median()), 1),
            })
    df_cv01 = pd.DataFrame(rows_dist)
    df_cv01.to_csv(out_root / "tables/cv01_bbox_size_distribution.csv", index=False, encoding="utf-8-sig")

    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Phân bố kích thước khung bao (Bounding Box) theo tứ phân vị ($Q_1 < {q1_val:,.1f}\text{{ px}}^2$; $Q_2\text{{--}}Q_3: [{q1_val:,.1f};\; {q3_val:,.1f}]\text{{ px}}^2$; $Q_4 > {q3_val:,.1f}\text{{ px}}^2$).}}",
        r"\label{tab:eda_bbox_size}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"\textbf{Tập dữ liệu} & \textbf{Lớp} & \textbf{Tổng BBox} & \textbf{Small ($Q_1$)} & \textbf{Medium ($Q_2\text{--}Q_3$)} & \textbf{Large ($Q_4$)} & \textbf{Trung vị ($\text{px}^2$)} \\",
        r"\midrule",
    ]
    for _, r in df_cv01.iterrows():
        latex_lines.append(
            f"{r['Tập dữ liệu']} & {r['Lớp']} & {r['Tổng BBox']} & "
            f"{r[col_s]} ({r['Small (%)']:.2f}\\%) & "
            f"{r[col_m]} ({r['Medium (%)']:.2f}\\%) & "
            f"{r[col_l]} ({r['Large (%)']:.2f}\\%) & "
            f"{r['Median (px²)']:,.1f} \\\\"
        )
        if r["Lớp"] == "Tất cả" and r["Tập dữ liệu"] != "All":
            latex_lines.append(r"\midrule")
    latex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (out_root / "tables/cv01_bbox_size_distribution.tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")

    # Biểu đồ 1: Cột phân bố Q1 / Q2-Q3 / Q4 trên Dev & Test
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    colors_cls = {"Drowning": "#E63946", "Swimming": "#1D3557"}
    short_labels = [
        f"Small (Q1)\n(< {q1_val:,.0f} px²)",
        f"Medium (Q2–Q3)\n({q1_val:,.0f}–{q3_val:,.0f} px²)",
        f"Large (Q4)\n(> {q3_val:,.0f} px²)",
    ]
    for ax, sp, title in zip(axes, ["Dev", "Test"], ["Tập Development (1.148 ảnh – 1.213 BBox)", "Tập Test (203 ảnh – 244 BBox)"]):
        sub_sp = anns_df[anns_df["split"] == sp]
        x_pos = np.arange(len(size_order))
        width = 0.36
        max_y = 1
        for i, cls_name in enumerate(["Drowning", "Swimming"]):
            sub_c = sub_sp[sub_sp["class_name"] == cls_name]
            counts = [int((sub_c["size_group"] == g).sum()) for g in size_order]
            pcts = [100.0 * c / max(len(sub_c), 1) for c in counts]
            max_y = max(max_y, max(counts))
            bars = ax.bar(x_pos + (i - 0.5) * width, counts, width, label=cls_name, color=colors_cls[cls_name], alpha=0.9)
            for bar, cnt, pct in zip(bars, counts, pcts):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_y * 0.015, f"{cnt}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_labels, fontsize=9.5)
        ax.set_ylabel("Số lượng Bounding Box", fontsize=10.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_ylim(0, max_y * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=9.5)

    plt.suptitle("Phân bố kích thước đối tượng theo tứ phân vị Q1 / Q2–Q3 / Q4 (CV-01)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_root / "figures/cv01_bbox_size_distribution.png", bbox_inches="tight", dpi=300)
    fig.savefig(out_root / "figures/cv01_bbox_size_distribution.pdf", bbox_inches="tight")
    plt.close(fig)

    # Biểu đồ 2: Lưới ảnh mẫu 3x4
    def pick_samples(df_grp: pd.DataFrame, n_samples: int = 4) -> List[pd.Series]:
        df_sorted = df_grp.sort_values("area").reset_index(drop=True)
        chosen, used_imgs = [], set()
        for idx_q, q in enumerate(np.linspace(0.10, 0.90, n_samples)):
            target_cls = "Drowning" if idx_q % 2 == 0 else "Swimming"
            sub_c = df_sorted[(df_sorted["class_name"] == target_cls) & (~df_sorted["image_id"].isin(used_imgs))]
            if sub_c.empty:
                sub_c = df_sorted[~df_sorted["image_id"].isin(used_imgs)]
            if sub_c.empty:
                break
            row = sub_c.iloc[min(int(round(q * (len(sub_c) - 1))), len(sub_c) - 1)]
            chosen.append(row)
            used_imgs.add(row["image_id"])
        return chosen

    box_colors = {"Drowning": "#FF2A2A", "Swimming": "#00B4FF"}
    group_specs = [
        ("Small (Q1)", f"< {q1_val:,.0f} px²"),
        ("Medium (Q2-Q3)", f"{q1_val:,.0f}–{q3_val:,.0f} px²"),
        ("Large (Q4)", f"> {q3_val:,.0f} px²"),
    ]
    fig2, axes2 = plt.subplots(3, 4, figsize=(16.5, 12.8), dpi=300)
    for r_idx, (grp_name, grp_desc) in enumerate(group_specs):
        df_g = anns_df[anns_df["size_group"] == grp_name]
        samples = pick_samples(df_g, n_samples=4)
        for c_idx in range(4):
            ax = axes2[r_idx, c_idx]
            if c_idx >= len(samples):
                ax.axis("off")
                continue
            row = samples[c_idx]
            img_rgb = cv2.cvtColor(cv2.imread(img_id_to_info[int(row["image_id"])]["img_path"]), cv2.COLOR_BGR2RGB)
            H = img_rgb.shape[0]
            ax.imshow(img_rgb)
            for _, a in anns_df[anns_df["image_id"] == row["image_id"]].iterrows():
                is_focus = a["ann_id"] == row["ann_id"]
                col = box_colors[a["class_name"]]
                ax.add_patch(patches.Rectangle((a["x"], a["y"]), a["w"], a["h"], linewidth=2.4 if is_focus else 1.2, edgecolor=col, facecolor="none", linestyle="-" if is_focus else "--"))
                yt = max(14, a["y"] - 5) if a["y"] > 22 else min(H - 8, a["y"] + a["h"] + 13)
                ax.text(max(2, a["x"]), yt, f"{a['class_name']}: {a['area']:,.0f} px²", color="white", fontsize=7.0, fontweight="bold" if is_focus else "normal", bbox=dict(boxstyle="round,pad=0.18", facecolor=col, alpha=0.92 if is_focus else 0.65, edgecolor="none"))
            if c_idx == 0:
                ax.set_ylabel(f"{grp_name}\n{grp_desc}\n(n = {len(df_g)} bbox)", fontsize=9.5, fontweight="bold", labelpad=8)
            ax.set_title(f"[{row['split']}] {row['class_name']} | {row['area']:,.0f} px²", fontsize=8.8, fontweight="bold", pad=5)
            ax.set_xticks([])
            ax.set_yticks([])

    fig2.legend(
        handles=[
            patches.Patch(edgecolor="#FF2A2A", facecolor="none", linewidth=2.2, label="Drowning (Đuối nước)"),
            patches.Patch(edgecolor="#00B4FF", facecolor="none", linewidth=2.2, label="Swimming (Bơi bình thường)"),
        ],
        loc="lower center", ncol=2, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.01),
    )
    plt.suptitle("Ảnh mẫu minh họa 3 nhóm kích thước theo tứ phân vị Q1 / Q2–Q3 / Q4 (CV-01)", fontsize=13, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig2.savefig(out_root / "figures/cv01_bbox_size_samples_grid.png", bbox_inches="tight", dpi=300)
    fig2.savefig(out_root / "figures/cv01_bbox_size_samples_grid.pdf", bbox_inches="tight")
    plt.close(fig2)

    # Xuất Ground Truth dùng chung CV10_GT/test_gt.json
    test_img_ids = set(images_df[images_df["split"] == "Test"]["image_id"].tolist())
    test_gt_coco = {
        "info": {
            "description": "Drowning Detection Test Set GT (203 images) - Prepared by CV01",
            "size_rule": "Small = Q1 (< q1_small_threshold_px2), Medium = Q2-Q3, Large = Q4",
            "q1_small_threshold_px2": round(q1_val, 4),
            "q3_large_threshold_px2": round(q3_val, 4),
        },
        "licenses": coco_raw.get("licenses", []),
        "images": [{**dict(im), "file_name": Path(im["file_name"]).name} for im in coco_raw["images"] if int(im["id"]) in test_img_ids],
        "annotations": [
            {**dict(a), "area": round(float(a["bbox"][2]) * float(a["bbox"][3]), 4), "iscrowd": int(a.get("iscrowd", 0))}
            for a in coco_raw["annotations"]
            if int(a["image_id"]) in test_img_ids
        ],
        "categories": coco_raw["categories"],
    }
    test_gt_path = out_root / "CV10_GT/test_gt.json"
    test_gt_path.write_text(json.dumps(test_gt_coco, ensure_ascii=False, indent=2), encoding="utf-8")
    coco_verify = COCO(str(test_gt_path))
    print(f"[CV-01] Đã xuất {test_gt_path}: {len(coco_verify.getImgIds())} ảnh, {len(coco_verify.getAnnIds())} bbox.")
    return q1_val, q3_val


# ==============================================================================
# CV-02: CHỒNG LẤP (IoU), TỶ LỆ KHUNG HÌNH & TƯƠNG PHẢN DƯỚI NƯỚC
# ==============================================================================
def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def run_cv02(images_df: pd.DataFrame, anns_df: pd.DataFrame, img_id_to_info: Dict[int, dict], anns_by_img: Dict[int, pd.DataFrame], out_root: Path) -> None:
    print("\n[CV-02] Đang tính chồng lấp IoU, Aspect Ratio và tương phản dưới nước...")
    pair_ious, img_max_iou, box_max_iou = [], {}, {}

    for _, row in images_df.iterrows():
        iid = int(row["image_id"])
        g = anns_by_img.get(iid, pd.DataFrame())
        boxes = g[["x", "y", "w", "h"]].values.tolist() if not g.empty else []
        ann_ids = g["ann_id"].tolist() if not g.empty else []
        for aid in ann_ids:
            box_max_iou[aid] = 0.0
        max_i = 0.0
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                iou = _compute_iou(boxes[i], boxes[j])
                pair_ious.append(iou)
                max_i = max(max_i, iou)
                box_max_iou[ann_ids[i]] = max(box_max_iou[ann_ids[i]], iou)
                box_max_iou[ann_ids[j]] = max(box_max_iou[ann_ids[j]], iou)
        img_max_iou[iid] = max_i

    images_df["max_iou"] = images_df["image_id"].map(img_max_iou)
    anns_df["max_iou"] = anns_df["ann_id"].map(box_max_iou)

    local_contrasts, rms_contrasts, weber_contrasts = [], [], []
    gray_cache: Dict[int, np.ndarray] = {}
    for _, ann in anns_df.iterrows():
        iid = int(ann["image_id"])
        if iid not in gray_cache:
            bgr = cv2.imread(img_id_to_info[iid]["img_path"])
            gray_cache[iid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = gray_cache[iid]
        H, W = gray.shape

        x1, y1 = max(0, int(round(ann["x"]))), max(0, int(round(ann["y"])))
        x2, y2 = min(W, int(round(ann["x"] + ann["w"]))), min(H, int(round(ann["y"] + ann["h"])))
        fg = gray[y1:y2, x1:x2]
        if fg.size == 0:
            local_contrasts.append(0.0)
            rms_contrasts.append(0.0)
            weber_contrasts.append(0.0)
            continue

        pad_x = max(4, int(round(0.25 * (x2 - x1))))
        pad_y = max(4, int(round(0.25 * (y2 - y1))))
        bx1, by1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        bx2, by2 = min(W, x2 + pad_x), min(H, y2 + pad_y)
        mask_bg = np.ones((by2 - by1, bx2 - bx1), dtype=bool)
        mask_bg[(y1 - by1):(y2 - by1), (x1 - bx1):(x2 - bx1)] = False
        bg_pixels = gray[by1:by2, bx1:bx2][mask_bg]

        mu_fg = float(fg.mean())
        mu_bg = float(bg_pixels.mean()) if bg_pixels.size > 0 else float(gray.mean())
        local_contrasts.append(abs(mu_fg - mu_bg) / (mu_fg + mu_bg + 1e-6))
        rms_contrasts.append(float(fg.std()) / (mu_fg + 1e-6))
        weber_contrasts.append(abs(mu_fg - mu_bg) / (mu_bg + 1e-6))

    gray_cache.clear()
    anns_df["local_contrast"] = local_contrasts
    anns_df["rms_contrast"] = rms_contrasts
    anns_df["weber_contrast"] = weber_contrasts

    pair_arr = np.array(pair_ious)
    d_sub = anns_df[anns_df["class_name"] == "Drowning"]
    s_sub = anns_df[anns_df["class_name"] == "Swimming"]

    rows_cv02 = [
        {"Nhóm chỉ số": f"Chồng lấp (Cặp BBox, N={len(pair_arr)})", "Chỉ tiêu": "Tỷ lệ cặp IoU > 0", "Toàn bộ (1.351 ảnh)": f"{(pair_arr > 0).sum()}/{len(pair_arr)} ({100*(pair_arr > 0).mean():.2f}%)", "Drowning": "-", "Swimming": "-"},
        {"Nhóm chỉ số": "Chồng lấp (Cặp BBox)", "Chỉ tiêu": "Tỷ lệ cặp IoU >= 0.20", "Toàn bộ (1.351 ảnh)": f"{(pair_arr >= 0.20).sum()}/{len(pair_arr)} ({100*(pair_arr >= 0.20).mean():.2f}%)", "Drowning": "-", "Swimming": "-"},
        {"Nhóm chỉ số": "Chồng lấp (Cặp BBox)", "Chỉ tiêu": "Tỷ lệ cặp IoU >= 0.30", "Toàn bộ (1.351 ảnh)": f"{(pair_arr >= 0.30).sum()}/{len(pair_arr)} ({100*(pair_arr >= 0.30).mean():.2f}%)", "Drowning": "-", "Swimming": "-"},
        {"Nhóm chỉ số": "Chồng lấp (Cấp BBox)", "Chỉ tiêu": "BBox có chồng lấp IoU > 0", "Toàn bộ (1.351 ảnh)": f"{(anns_df['max_iou'] > 0).sum()}/{len(anns_df)} ({100*(anns_df['max_iou'] > 0).mean():.2f}%)", "Drowning": f"{100*(d_sub['max_iou'] > 0).mean():.2f}%", "Swimming": f"{100*(s_sub['max_iou'] > 0).mean():.2f}%"},
        {"Nhóm chỉ số": "Chồng lấp (Cấp BBox)", "Chỉ tiêu": "BBox có chồng lấp IoU >= 0.20", "Toàn bộ (1.351 ảnh)": f"{(anns_df['max_iou'] >= 0.20).sum()}/{len(anns_df)} ({100*(anns_df['max_iou'] >= 0.20).mean():.2f}%)", "Drowning": f"{100*(d_sub['max_iou'] >= 0.20).mean():.2f}%", "Swimming": f"{100*(s_sub['max_iou'] >= 0.20).mean():.2f}%"},
        {"Nhóm chỉ số": "Chồng lấp (Cấp BBox)", "Chỉ tiêu": "BBox có chồng lấp IoU >= 0.30", "Toàn bộ (1.351 ảnh)": f"{(anns_df['max_iou'] >= 0.30).sum()}/{len(anns_df)} ({100*(anns_df['max_iou'] >= 0.30).mean():.2f}%)", "Drowning": f"{100*(d_sub['max_iou'] >= 0.30).mean():.2f}%", "Swimming": f"{100*(s_sub['max_iou'] >= 0.30).mean():.2f}%"},
        {"Nhóm chỉ số": "Tỷ lệ khung hình (w/h)", "Chỉ tiêu": "Trung vị (IQR)", "Toàn bộ (1.351 ảnh)": f"{anns_df['aspect_ratio'].median():.2f} ({anns_df['aspect_ratio'].quantile(0.25):.2f}–{anns_df['aspect_ratio'].quantile(0.75):.2f})", "Drowning": f"{d_sub['aspect_ratio'].median():.2f}", "Swimming": f"{s_sub['aspect_ratio'].median():.2f}"},
        {"Nhóm chỉ số": "Tỷ lệ khung hình (w/h)", "Chỉ tiêu": "Trung bình ± Độ lệch chuẩn", "Toàn bộ (1.351 ảnh)": f"{anns_df['aspect_ratio'].mean():.2f} ± {anns_df['aspect_ratio'].std():.2f}", "Drowning": f"{d_sub['aspect_ratio'].mean():.2f} ± {d_sub['aspect_ratio'].std():.2f}", "Swimming": f"{s_sub['aspect_ratio'].mean():.2f} ± {s_sub['aspect_ratio'].std():.2f}"},
        {"Nhóm chỉ số": "Tương phản dưới nước", "Chỉ tiêu": "Michelson Contrast (Mean ± Std)", "Toàn bộ (1.351 ảnh)": f"{anns_df['local_contrast'].mean():.3f} ± {anns_df['local_contrast'].std():.3f}", "Drowning": f"{d_sub['local_contrast'].mean():.3f} ± {d_sub['local_contrast'].std():.3f}", "Swimming": f"{s_sub['local_contrast'].mean():.3f} ± {s_sub['local_contrast'].std():.3f}"},
        {"Nhóm chỉ số": "Tương phản dưới nước", "Chỉ tiêu": "Tỷ lệ tương phản thấp (C < 0.15)", "Toàn bộ (1.351 ảnh)": f"{100*(anns_df['local_contrast'] < 0.15).mean():.2f}%", "Drowning": f"{100*(d_sub['local_contrast'] < 0.15).mean():.2f}%", "Swimming": f"{100*(s_sub['local_contrast'] < 0.15).mean():.2f}%"},
    ]
    df_cv02 = pd.DataFrame(rows_cv02)
    df_cv02.to_csv(out_root / "tables/cv02_occlusion_aspect_contrast.csv", index=False, encoding="utf-8-sig")

    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Thống kê mức độ chồng lấp (IoU), tỷ lệ khung hình ($w/h$) và độ tương phản cục bộ dưới nước trên toàn bộ 1.351 ảnh.}",
        r"\label{tab:eda_occlusion_contrast}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"\textbf{Nhóm chỉ số} & \textbf{Chỉ tiêu} & \textbf{Toàn bộ (1.351 ảnh)} & \textbf{Drowning} & \textbf{Swimming} \\",
        r"\midrule",
    ]
    for _, r in df_cv02.iterrows():
        v_all = str(r["Toàn bộ (1.351 ảnh)"]).replace("%", r"\%").replace("±", r"$\pm$").replace(">=", r"$\ge$")
        v_d = str(r["Drowning"]).replace("%", r"\%").replace("±", r"$\pm$")
        v_s = str(r["Swimming"]).replace("%", r"\%").replace("±", r"$\pm$")
        ct = str(r["Chỉ tiêu"]).replace(">=", r"$\ge$")
        latex_lines.append(f"{r['Nhóm chỉ số']} & {ct} & {v_all} & {v_d} & {v_s} \\\\")
    latex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (out_root / "tables/cv02_occlusion_aspect_contrast.tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")

    # Biểu đồ 3 panel
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
    pair_counts = [int((pair_arr > 0).sum()), int((pair_arr >= 0.20).sum()), int((pair_arr >= 0.30).sum())]
    box_counts = [int((anns_df["max_iou"] > 0).sum()), int((anns_df["max_iou"] >= 0.20).sum()), int((anns_df["max_iou"] >= 0.30).sum())]
    xp = np.arange(3)
    axes[0].bar(xp - 0.18, pair_counts, 0.35, label=f"Cặp BBox (N={len(pair_arr)})", color="#457B9D")
    axes[0].bar(xp + 0.18, box_counts, 0.35, label=f"Số BBox bị chồng lấp (N={len(anns_df)})", color="#E63946")
    for idx, (pc, bc) in enumerate(zip(pair_counts, box_counts)):
        axes[0].text(idx - 0.18, pc + 1.5, str(pc), ha="center", fontsize=8.5, fontweight="bold")
        axes[0].text(idx + 0.18, bc + 1.5, str(bc), ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(["IoU > 0", "IoU ≥ 0.20", "IoU ≥ 0.30"])
    axes[0].set_ylabel("Số lượng")
    axes[0].set_title("(a) Phân bố mức độ chồng lấp IoU", fontweight="bold")
    axes[0].set_ylim(0, max(box_counts + [1]) * 1.2)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    for cls_name, col in [("Drowning", "#E63946"), ("Swimming", "#1D3557")]:
        vals = anns_df[anns_df["class_name"] == cls_name]["aspect_ratio"].clip(upper=4.0)
        axes[1].hist(vals, bins=30, alpha=0.6, label=f"{cls_name} (med={vals.median():.2f})", color=col, density=True)
    axes[1].axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="Tỷ lệ vuông (w/h = 1.0)")
    axes[1].set_xlabel("Tỷ lệ khung hình (Aspect Ratio = w / h)")
    axes[1].set_ylabel("Mật độ xác suất")
    axes[1].set_title("(b) Phân bố Aspect Ratio theo lớp", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5)

    for cls_name, col in [("Drowning", "#E63946"), ("Swimming", "#1D3557")]:
        vals = anns_df[anns_df["class_name"] == cls_name]["local_contrast"]
        axes[2].hist(vals, bins=30, alpha=0.6, label=f"{cls_name} (mean={vals.mean():.3f})", color=col, density=True)
    axes[2].axvline(0.15, color="darkorange", linestyle="--", linewidth=1.2, label="Ngưỡng tương phản thấp (0.15)")
    axes[2].set_xlabel("Độ tương phản cục bộ Michelson (C)")
    axes[2].set_ylabel("Mật độ xác suất")
    axes[2].set_title("(c) Độ tương phản giữa người và nền nước", fontweight="bold")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=8.5)

    plt.suptitle("Phân tích che khuất, tỷ lệ khung hình và tương phản dưới nước (CV-02)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_root / "figures/cv02_occlusion_aspect_contrast.png", bbox_inches="tight", dpi=300)
    fig.savefig(out_root / "figures/cv02_occlusion_aspect_contrast.pdf", bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# CV-03: ĐỘ SÁNG, CHÓI LÓA MẶT NƯỚC, MẬT ĐỘ NGƯỜI & SPATIAL HEATMAP
# ==============================================================================
def run_cv03(images_df: pd.DataFrame, anns_df: pd.DataFrame, img_id_to_info: Dict[int, dict], anns_by_img: Dict[int, pd.DataFrame], out_root: Path) -> None:
    print("\n[CV-03] Đang phân tích độ sáng, chói lóa, mật độ người và Spatial Heatmap...")
    grid_size = 200
    video_heatmaps: Dict[str, dict] = {}
    class_heatmaps = {
        "Drowning": np.zeros((grid_size, grid_size), dtype=np.float64),
        "Swimming": np.zeros((grid_size, grid_size), dtype=np.float64),
    }

    img_brightness, img_glare_ratio = [], []
    hsv_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for _, row in images_df.iterrows():
        iid = int(row["image_id"])
        vid = row["video_id"]
        hsv = cv2.cvtColor(cv2.imread(row["img_path"]), cv2.COLOR_BGR2HSV)
        _, s_img, v_img = cv2.split(hsv)
        hsv_cache[iid] = (s_img, v_img)
        H, W = v_img.shape

        img_brightness.append(float(v_img.mean()))
        img_glare_ratio.append(float(((v_img >= 240) & (s_img <= 45)).mean()) * 100.0)

        video_heatmaps.setdefault(vid, {"sum_map": np.zeros((grid_size, grid_size), dtype=np.float64), "n_imgs": 0})
        video_heatmaps[vid]["n_imgs"] += 1

        for _, a in anns_by_img.get(iid, pd.DataFrame()).iterrows():
            nx1 = max(0, min(grid_size - 1, int(np.floor((a["x"] / W) * grid_size))))
            ny1 = max(0, min(grid_size - 1, int(np.floor((a["y"] / H) * grid_size))))
            nx2 = max(nx1 + 1, min(grid_size, int(np.ceil(((a["x"] + a["w"]) / W) * grid_size))))
            ny2 = max(ny1 + 1, min(grid_size, int(np.ceil(((a["y"] + a["h"]) / H) * grid_size))))
            video_heatmaps[vid]["sum_map"][ny1:ny2, nx1:nx2] += 1.0
            class_heatmaps[a["class_name"]][ny1:ny2, nx1:nx2] += 1.0

    images_df["mean_brightness"] = img_brightness
    images_df["glare_pct"] = img_glare_ratio

    ann_foam_ratio, ann_glare_ratio = [], []
    for _, a in anns_df.iterrows():
        s_img, v_img = hsv_cache[int(a["image_id"])]
        H, W = v_img.shape
        x1, y1 = max(0, int(a["x"])), max(0, int(a["y"]))
        x2, y2 = min(W, int(a["x"] + a["w"])), min(H, int(a["y"] + a["h"]))
        rv, rs = v_img[y1:y2, x1:x2], s_img[y1:y2, x1:x2]
        if rv.size == 0:
            ann_foam_ratio.append(0.0)
            ann_glare_ratio.append(0.0)
        else:
            ann_foam_ratio.append(float(((rv >= 215) & (rs <= 55)).mean()) * 100.0)
            ann_glare_ratio.append(float(((rv >= 240) & (rs <= 40)).mean()) * 100.0)

    hsv_cache.clear()
    anns_df["foam_pct"] = ann_foam_ratio
    anns_df["glare_box_pct"] = ann_glare_ratio

    video_balanced_heatmap = np.zeros((grid_size, grid_size), dtype=np.float64)
    for d in video_heatmaps.values():
        if d["n_imgs"] > 0:
            video_balanced_heatmap += d["sum_map"] / d["n_imgs"]
    video_balanced_heatmap /= max(len(video_heatmaps), 1)

    n1 = int((images_df["num_boxes"] == 1).sum())
    n2 = int((images_df["num_boxes"] == 2).sum())
    n3p = int((images_df["num_boxes"] >= 3).sum())
    g_low = int((images_df["glare_pct"] < 2.0).sum())
    g_mid = int(((images_df["glare_pct"] >= 2.0) & (images_df["glare_pct"] <= 10.0)).sum())
    g_high = int((images_df["glare_pct"] > 10.0).sum())

    rows_cv03 = [
        {"Nhóm phân tích": "Độ sáng ảnh (HSV-V)", "Chỉ tiêu": "Độ sáng trung bình (Mean ± Std)", "Giá trị": f"{images_df['mean_brightness'].mean():.2f} ± {images_df['mean_brightness'].std():.2f}"},
        {"Nhóm phân tích": "Chói lóa mặt nước", "Chỉ tiêu": "Tỷ lệ pixel chói lóa trung bình / ảnh", "Giá trị": f"{images_df['glare_pct'].mean():.2f}% (Median: {images_df['glare_pct'].median():.2f}%)"},
        {"Nhóm phân tích": "Chói lóa mặt nước", "Chỉ tiêu": "Phân nhóm mức chói lóa (<2% / 2–10% / >10%)", "Giá trị": f"{g_low} ({100*g_low/len(images_df):.1f}%) / {g_mid} ({100*g_mid/len(images_df):.1f}%) / {g_high} ({100*g_high/len(images_df):.1f}%)"},
        {"Nhóm phân tích": "Mật độ người / ảnh", "Chỉ tiêu": "1 người / 2 người / ≥3 người", "Giá trị": f"{n1} ({100*n1/len(images_df):.1f}%) / {n2} ({100*n2/len(images_df):.1f}%) / {n3p} ({100*n3p/len(images_df):.1f}%)"},
        {"Nhóm phân tích": "Mật độ người / ảnh", "Chỉ tiêu": "Trung bình ± Độ lệch chuẩn (Max)", "Giá trị": f"{images_df['num_boxes'].mean():.2f} ± {images_df['num_boxes'].std():.2f} (Max: {images_df['num_boxes'].max()})"},
    ]
    df_cv03 = pd.DataFrame(rows_cv03)
    df_cv03.to_csv(out_root / "tables/cv03_brightness_density_spatial.csv", index=False, encoding="utf-8-sig")

    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Thống kê điều kiện độ sáng, hiện tượng chói lóa bề mặt nước và mật độ đối tượng trên 1.351 ảnh.}",
        r"\label{tab:eda_brightness_density}",
        r"\begin{tabular}{llc}",
        r"\toprule",
        r"\textbf{Nhóm phân tích} & \textbf{Chỉ tiêu} & \textbf{Kết quả (1.351 ảnh)} \\",
        r"\midrule",
    ]
    for _, r in df_cv03.iterrows():
        val = str(r["Giá trị"]).replace("%", r"\%").replace("±", r"$\pm$")
        ct = str(r["Chỉ tiêu"]).replace("%", r"\%").replace("≥", r"$\ge$")
        latex_lines.append(f"{r['Nhóm phân tích']} & {ct} & {val} \\\\")
    latex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out_root / "tables/cv03_brightness_density_spatial.tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")

    # Biểu đồ 3A: Độ sáng, chói lóa & mật độ
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
    axes[0].hist(images_df["mean_brightness"], bins=30, color="#2A9D8F", edgecolor="white", alpha=0.9)
    axes[0].axvline(images_df["mean_brightness"].mean(), color="#E63946", linestyle="--", linewidth=1.5, label=f"Mean = {images_df['mean_brightness'].mean():.1f}")
    axes[0].set_xlabel("Độ sáng trung bình ảnh (kênh V: 0–255)")
    axes[0].set_ylabel("Số lượng ảnh")
    axes[0].set_title("(a) Phân bố độ sáng toàn cục", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend()

    for ax, cats, vals, cols, offset, title in [
        (axes[1], ["Thấp\n(< 2%)", "Trung bình\n(2% – 10%)", "Cao / Chói gắt\n(> 10%)"], [g_low, g_mid, g_high], ["#457B9D", "#F4A261", "#E63946"], 15, "(b) Phân nhóm mức độ chói lóa mặt nước"),
        (axes[2], ["1 người/ảnh", "2 người/ảnh", "≥ 3 người/ảnh"], [n1, n2, n3p], ["#1D3557", "#457B9D", "#E76F51"], 18, "(c) Mật độ đối tượng trên mỗi khung hình"),
    ]:
        bars = ax.bar(cats, vals, color=cols, width=0.52)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + offset, f"{v}\n({100*v/len(images_df):.1f}%)", ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel("Số lượng ảnh")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.suptitle("Phân tích độ sáng, chói lóa bề mặt nước và mật độ đối tượng (CV-03)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_root / "figures/cv03_brightness_density.png", bbox_inches="tight", dpi=300)
    fig.savefig(out_root / "figures/cv03_brightness_density.pdf", bbox_inches="tight")
    plt.close(fig)

    # Biểu đồ 3B: Spatial Heatmap
    fig2, axes2 = plt.subplots(2, 3, figsize=(16, 9.5), dpi=300)
    panels_top = [
        (video_balanced_heatmap, f"Trung bình cân bằng {len(video_heatmaps)} nhóm video\n(Tránh thiên lệch video dài)", "inferno"),
        (class_heatmaps["Drowning"] / max(class_heatmaps["Drowning"].max(), 1), "Phân bố không gian lớp Drowning", "Reds"),
        (class_heatmaps["Swimming"] / max(class_heatmaps["Swimming"].max(), 1), "Phân bố không gian lớp Swimming", "Blues"),
    ]
    for ax, (hmap, title, cmap) in zip(axes2[0], panels_top):
        im = ax.imshow(hmap, cmap=cmap, extent=[0, 1, 1, 0], aspect="equal")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Tọa độ ngang chuẩn hóa (x / W)")
        ax.set_ylabel("Tọa độ dọc chuẩn hóa (y / H)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax, vid in zip(axes2[1], images_df["video_id"].value_counts().head(3).index.tolist()):
        vmap = video_heatmaps[vid]["sum_map"] / max(video_heatmaps[vid]["n_imgs"], 1)
        im = ax.imshow(vmap, cmap="viridis", extent=[0, 1, 1, 0], aspect="equal")
        ax.set_title(f"Nhóm video: {vid[:26]}\n({video_heatmaps[vid]['n_imgs']} ảnh)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Tọa độ ngang chuẩn hóa (x / W)")
        ax.set_ylabel("Tọa độ dọc chuẩn hóa (y / H)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Bản đồ Spatial Heatmap phân bố vị trí vật thể theo nhóm video và theo lớp (CV-03)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig2.savefig(out_root / "figures/cv03_spatial_heatmap.png", bbox_inches="tight", dpi=300)
    fig2.savefig(out_root / "figures/cv03_spatial_heatmap.pdf", bbox_inches="tight")
    plt.close(fig2)


# ==============================================================================
# CV-04: 4 LƯỚI ẢNH MINH HỌA THÁCH THỨC (6 ẢNH/LƯỚI)
# ==============================================================================
def run_cv04(images_df: pd.DataFrame, anns_df: pd.DataFrame, anns_by_img: Dict[int, pd.DataFrame], out_root: Path) -> None:
    print("\n[CV-04] Đang xuất 4 lưới ảnh minh họa thách thức (6 ảnh/lưới)...")

    def select_diverse(cand_df: pd.DataFrame, sort_col: str, ascending: bool, n: int = 6) -> pd.DataFrame:
        df_sorted = cand_df.sort_values(by=sort_col, ascending=ascending)
        chosen, used_vids, used_imgs = [], set(), set()
        for _, r in df_sorted.iterrows():
            if r["image_id"] not in used_imgs and r["video_id"] not in used_vids:
                chosen.append(r)
                used_vids.add(r["video_id"])
                used_imgs.add(r["image_id"])
                if len(chosen) == n:
                    break
        if len(chosen) < n:
            for _, r in df_sorted.iterrows():
                if r["image_id"] not in used_imgs:
                    chosen.append(r)
                    used_imgs.add(r["image_id"])
                    if len(chosen) == n:
                        break
        return pd.DataFrame(chosen)

    images_df["min_box_area"] = images_df["image_id"].map(anns_df.groupby("image_id")["area"].min())
    images_df["max_foam_pct"] = images_df["image_id"].map(anns_df.groupby("image_id")["foam_pct"].max())
    images_df["min_contrast"] = images_df["image_id"].map(anns_df.groupby("image_id")["local_contrast"].min())
    images_df["foam_score"] = images_df["max_foam_pct"] * (1.0 - images_df["min_contrast"].clip(0, 1))

    crowded = images_df[images_df["num_boxes"] >= 2].copy()
    crowded["crowd_score"] = crowded["max_iou"] * 10.0 + crowded["num_boxes"]

    grids = [
        (select_diverse(images_df, "min_box_area", True), "1_Small_Objects", "Nhóm thách thức 1: Vật thể kích thước nhỏ ở khoảng cách xa (CV-04)", lambda r: f"Min Area = {r['min_box_area']:.0f} px² | Video: {r['video_id'][:16]}", "cv04_grid_1_small_objects"),
        (select_diverse(images_df, "foam_score", False), "2_Foam_Occlusion", "Nhóm thách thức 2: Bọt sóng trắng xóa che khuất & suy giảm tương phản (CV-04)", lambda r: f"Bọt sóng = {r['max_foam_pct']:.1f}% | Contrast = {r['min_contrast']:.2f}", "cv04_grid_2_foam_occlusion"),
        (select_diverse(images_df, "glare_pct", False), "3_Water_Glare", "Nhóm thách thức 3: Phản xạ ánh sáng & chói lóa bề mặt nước (CV-04)", lambda r: f"Tỷ lệ chói lóa (Glare) = {r['glare_pct']:.1f}% | V_mean = {r['mean_brightness']:.0f}", "cv04_grid_3_water_glare"),
        (select_diverse(crowded, "crowd_score", False), "4_Crowded_Overlap", "Nhóm thách thức 4: Mật độ đông người & chồng lấp Bounding Box (CV-04)", lambda r: f"Số người = {r['num_boxes']} | Max IoU = {r['max_iou']:.2f}", "cv04_grid_4_crowded_overlap"),
    ]

    cls_colors = {"Drowning": "#FF2A2A", "Swimming": "#00D4FF"}
    selected_log: List[dict] = []

    for sub_df, g_code, title, metric_fn, out_stem in grids:
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.8), dpi=300)
        for idx, (_, row) in enumerate(sub_df.iterrows()):
            ax = axes.flat[idx]
            ax.imshow(cv2.cvtColor(cv2.imread(row["img_path"]), cv2.COLOR_BGR2RGB))
            for _, a in anns_by_img.get(int(row["image_id"]), pd.DataFrame()).iterrows():
                col = cls_colors[a["class_name"]]
                ax.add_patch(patches.Rectangle((a["x"], a["y"]), a["w"], a["h"], linewidth=2.4, edgecolor=col, facecolor="none"))
                ax.text(a["x"], max(14, a["y"] - 5), f"{a['class_name']} ({int(a['w'])}x{int(a['h'])})", color="white", fontsize=8.5, fontweight="bold", bbox=dict(facecolor=col, alpha=0.88, edgecolor="none", pad=1.8))
            sub_info = metric_fn(row)
            ax.set_title(f"[{row['split']}] {row['file_name'][:24]}...\n{sub_info}", fontsize=9.2, fontweight="bold")
            ax.axis("off")
            selected_log.append({
                "Nhóm thách thức": g_code,
                "STT": idx + 1,
                "Split": row["split"],
                "image_id": int(row["image_id"]),
                "file_name": row["file_name"],
                "video_id": row["video_id"],
                "Thông số minh họa": sub_info,
            })

        fig.legend(
            handles=[
                patches.Patch(facecolor="none", edgecolor=cls_colors["Drowning"], linewidth=2.5, label="Drowning (Đuối nước)"),
                patches.Patch(facecolor="none", edgecolor=cls_colors["Swimming"], linewidth=2.5, label="Swimming (Bơi bình thường)"),
            ],
            loc="upper right", frameon=True, fontsize=10, bbox_to_anchor=(0.98, 0.99),
        )
        plt.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.965])
        fig.savefig(out_root / f"figures/{out_stem}.png", bbox_inches="tight", dpi=300)
        fig.savefig(out_root / f"figures/{out_stem}.pdf", bbox_inches="tight")
        plt.close(fig)

    pd.DataFrame(selected_log).to_csv(out_root / "tables/cv04_selected_challenge_images.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy EDA & Thách thức dữ liệu (CV-01 -> CV-04)")
    parser.add_argument("--data-root", type=str, default=None, help="Thư mục gốc chứa processed/annotations_coco.json")
    parser.add_argument("--out-root", type=str, default="/kaggle/working/nghi_cv01_cv04_outputs", help="Thư mục lưu kết quả")
    args = parser.parse_args()

    data_root = find_data_root(args.data_root)
    out_root = Path(args.out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    for sub in ("CV10_GT", "tables", "figures"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    coco_raw, images_df, anns_df, img_id_to_info, anns_by_img = load_clean_dataset(data_root)
    run_cv01(coco_raw, images_df, anns_df, img_id_to_info, out_root)
    run_cv02(images_df, anns_df, img_id_to_info, anns_by_img, out_root)
    run_cv03(images_df, anns_df, img_id_to_info, anns_by_img, out_root)
    run_cv04(images_df, anns_df, anns_by_img, out_root)

    zip_path = out_root.parent / f"{out_root.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_root.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out_root.parent))

    print(f"\n[HOÀN TẤT CV-01 -> CV-04] Đã lưu kết quả tại {out_root} và nén tại {zip_path}")


if __name__ == "__main__":
    main()
