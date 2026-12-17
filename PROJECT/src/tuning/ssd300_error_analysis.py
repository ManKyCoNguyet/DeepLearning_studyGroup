"""Phân tích lỗi SSD300 cho mục 4.5.1 của báo cáo (người viết: Danh).

Dùng predictions.json của best.pt 3 fold RQ1 (chỉ tập val của Development, không dùng Test).
Matching TP/FP/FN theo quy tắc chung của nhóm (src/visualization/error_analysis.py):
IoU >= 0.5, score >= 0.25. Phân tích thêm:
  * FP theo loại: nhầm lớp, trùng box (cùng lớp, IoU >= 0.5 với GT đã được khớp),
    định vị lệch (cùng lớp, 0.1 <= IoU < 0.5), nền (IoU < 0.1 với mọi GT).
  * FN theo nguyên nhân: nhầm lớp, định vị lệch, điểm thấp (< 0.25), bỏ sót hoàn toàn.
  * FN theo kích thước box, IoU của TP, score của TP/FP.
  * Kết quả theo từng video nguồn (mỗi video chỉ nằm trong tập val của 1 fold).

Chạy từ thư mục PROJECT:
    python -m src.tuning.ssd300_error_analysis
Kết quả: experiments/ssd300/rq1/error_analysis/*.csv và 3 hình trong reports/prism_sources/danh/figures/.
"""
import contextlib
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.visualization.error_analysis import iou_xywh, match_predictions

PROJECT_DIR = Path(__file__).resolve().parents[2]
RQ1_DIR = PROJECT_DIR / "experiments/ssd300/rq1"
OUT_DIR = RQ1_DIR / "error_analysis"
FIG_DIR = PROJECT_DIR / "reports/prism_sources/danh/figures"
GT_PATH = PROJECT_DIR / "data/processed/annotations_coco.json"
VIDEO_MAP_PATH = PROJECT_DIR / "data/metadata/video_mapping.csv"
IMAGE_DIR = PROJECT_DIR / "data/raw/images"
RUNS = {1: "ssd300_rq1_f1_s42_20261125-084120",
        2: "ssd300_rq1_f2_s42_20261125-085445",
        3: "ssd300_rq1_f3_s42_20261125-090620"}
CLASS_NAMES = {0: "Drowning", 1: "Swimming"}
SCORE_THR = 0.25
IOU_THR = 0.5
FP_TYPES = ["nham_lop", "trung_box", "dinh_vi_lech", "sai_lop_lech", "nen"]
FN_CAUSES = ["nham_lop", "dinh_vi_lech", "diem_thap", "bo_sot"]
MIN_IMAGES = 10                  # chỉ vẽ video có từ 10 ảnh val trở lên
SIZE_BINS = [("nho", 0, 32 ** 2), ("vua", 32 ** 2, 96 ** 2), ("lon", 96 ** 2, 1e12)]   # theo COCO


def load_video_map():
    """file_name -> source_video (bỏ BOM ở đầu file csv)."""
    video_of = {}
    with open(VIDEO_MAP_PATH, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            video_of[row["file_name"]] = row["source_video"]
    return video_of


def coco_map(coco_gt, preds, image_ids):
    """mAP@0.5:0.95 và mAP@0.5 trên một nhóm ảnh (tắt phần in ra của pycocotools)."""
    dets = [p for p in preds if p["image_id"] in image_ids]
    if not dets:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco_gt, coco_gt.loadRes(dets), iouType="bbox")
        ev.params.imgIds = sorted(image_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[0]), float(ev.stats[1])


def fp_type(fp):
    """Tách nhóm "localization" của quy tắc chung thành trùng box và định vị lệch."""
    if fp["fp_type"] == "class_confusion":
        return "nham_lop"
    if fp["fp_type"] == "localization":
        return "trung_box" if fp["iou"] >= IOU_THR else "dinh_vi_lech"
    # "background" của quy tắc chung: tách box sai lớp nhưng vẫn chồng lên người thật (IoU 0.1-0.5)
    # khỏi box nằm hẳn ở nền (IoU < 0.1 với mọi GT)
    return "sai_lop_lech" if fp["iou"] >= 0.1 else "nen"


def fn_cause(gt_box, gt_cls, preds_in_image):
    """Vì sao GT bị bỏ sót: xét các box mô hình đưa ra trong cùng ảnh."""
    if not preds_in_image:
        return "bo_sot"
    ious = iou_xywh([p["bbox"] for p in preds_in_image], [gt_box])[:, 0]
    shown = [(p, iou) for p, iou in zip(preds_in_image, ious) if p["score"] >= SCORE_THR]
    if any(p["category_id"] != gt_cls and iou >= IOU_THR for p, iou in shown):
        return "nham_lop"
    if any(p["category_id"] == gt_cls and 0.1 <= iou < IOU_THR for p, iou in shown):
        return "dinh_vi_lech"
    hidden = [(p, iou) for p, iou in zip(preds_in_image, ious) if p["score"] < SCORE_THR]
    if any(p["category_id"] == gt_cls and iou >= IOU_THR for p, iou in hidden):
        return "diem_thap"
    return "bo_sot"


def size_bin(box):
    area = box[2] * box[3]
    for name, lo, hi in SIZE_BINS:
        if lo <= area < hi:
            return name
    return "lon"


def analyse_fold(fold, coco_gt, gt_json, video_of, file_of):
    preds = json.loads((RQ1_DIR / RUNS[fold] / "predictions/predictions.json").read_text())
    image_ids = sorted({p["image_id"] for p in preds})
    m = match_predictions(preds, gt_json, IOU_THR, score_threshold=SCORE_THR, image_ids=image_ids)

    preds_by_image = defaultdict(list)
    for p in preds:
        preds_by_image[p["image_id"]].append(p)
    gt_by_image = defaultdict(list)
    for a in gt_json["annotations"]:
        if a["image_id"] in set(image_ids):
            gt_by_image[a["image_id"]].append(a)

    for fp in m["fp"]:
        fp["loai"] = fp_type(fp)
    for fn in m["fn"]:
        fn["nguyen_nhan"] = fn_cause(fn["bbox"], fn["category_id"], preds_by_image[fn["image_id"]])
        fn["kich_thuoc"] = size_bin(fn["bbox"])

    map5095, map50 = coco_map(coco_gt, preds, set(image_ids))
    all_gt = [a for img in image_ids for a in gt_by_image[img]]
    tp_iou = np.array([t["iou"] for t in m["tp"]])
    summary = {"fold": fold, "num_images": len(image_ids), "num_gt": len(all_gt),
               "map_50_95": round(map5095, 4), "map_50": round(map50, 4),
               "tp": len(m["tp"]), "fp": len(m["fp"]), "fn": len(m["fn"]),
               "tp_iou_mean": round(float(tp_iou.mean()), 3),
               "tp_iou_ge_075": round(float((tp_iou >= 0.75).mean()), 3),
               "tp_score_median": round(float(np.median([t["score"] for t in m["tp"]])), 3),
               "fp_score_median": round(float(np.median([f["score"] for f in m["fp"]])), 3),
               "fp_score_ge_07": sum(1 for f in m["fp"] if f["score"] >= 0.7)}
    fp_count = Counter(f["loai"] for f in m["fp"])
    for k in FP_TYPES:
        summary["fp_" + k] = fp_count[k]
    summary["fp_nham_lop_score_ge_07"] = sum(1 for f in m["fp"] if f["loai"] == "nham_lop" and f["score"] >= 0.7)
    fn_count = Counter(f["nguyen_nhan"] for f in m["fn"])
    for k in FN_CAUSES:
        summary["fn_" + k] = fn_count[k]
    for c, name in CLASS_NAMES.items():
        summary["fn_" + name] = sum(1 for f in m["fn"] if f["category_id"] == c)
        summary["gt_" + name] = sum(1 for a in all_gt if a["category_id"] == c)
    for name, _, _ in SIZE_BINS:
        n_gt = sum(1 for a in all_gt if size_bin(a["bbox"]) == name)
        n_fn = sum(1 for f in m["fn"] if f["kich_thuoc"] == name)
        summary["gt_" + name] = n_gt
        summary["recall_" + name] = round(1 - n_fn / n_gt, 3) if n_gt else ""

    # theo từng video nguồn
    videos = defaultdict(list)
    for img in image_ids:
        videos[video_of.get(file_of[img], "unknown")].append(img)
    video_rows = []
    for video, imgs in sorted(videos.items()):
        imgs_set = set(imgs)
        n_gt = sum(len(gt_by_image[i]) for i in imgs)
        tp = sum(1 for t in m["tp"] if t["image_id"] in imgs_set)
        fp = sum(1 for f in m["fp"] if f["image_id"] in imgs_set)
        fn = sum(1 for f in m["fn"] if f["image_id"] in imgs_set)
        v5095, v50 = coco_map(coco_gt, preds, imgs_set) if n_gt else (float("nan"), float("nan"))
        n_drown = sum(1 for i in imgs for a in gt_by_image[i] if a["category_id"] == 0)
        video_rows.append({"fold": fold, "video": video, "num_images": len(imgs), "num_gt": n_gt,
                           "gt_drowning": n_drown, "gt_swimming": n_gt - n_drown, "tp": tp, "fp": fp, "fn": fn,
                           "fp_nham_lop": sum(1 for f in m["fp"] if f["image_id"] in imgs_set and f["loai"] == "nham_lop"),
                           "precision": round(tp / (tp + fp), 3) if tp + fp else "",
                           "recall": round(tp / n_gt, 3) if n_gt else "",
                           "map_50_95": round(v5095, 3), "map_50": round(v50, 3)})
    return summary, video_rows, m, preds_by_image, gt_by_image


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Đã ghi", path.relative_to(PROJECT_DIR))


def plot_breakdown(summaries, path):
    """(a) loại FP, (b) nguyên nhân FN, (c) recall theo kích thước box."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    folds = [f"Fold {s['fold']}" for s in summaries]
    labels_fp = {"nham_lop": "Nhầm lớp", "trung_box": "Trùng box", "dinh_vi_lech": "Định vị lệch",
                 "sai_lop_lech": "Sai lớp và lệch", "nen": "Nền"}
    labels_fn = {"nham_lop": "Nhầm lớp", "dinh_vi_lech": "Định vị lệch", "diem_thap": "Điểm < 0.25",
                 "bo_sot": "Bỏ sót hoàn toàn"}
    colors_fp = ["#d62728", "#ff7f0e", "#1f77b4", "#9467bd", "#7f7f7f"]
    colors_fn = ["#d62728", "#1f77b4", "#2ca02c", "#7f7f7f"]
    for ax, key, labels, colors, title in [
            (axes[0], "fp_", labels_fp, colors_fp, "(a) False positive theo loại"),
            (axes[1], "fn_", labels_fn, colors_fn, "(b) False negative theo nguyên nhân")]:
        bottom = np.zeros(len(summaries))
        for (k, lab), col in zip(labels.items(), colors):
            vals = np.array([s[key + k] for s in summaries])
            ax.bar(folds, vals, bottom=bottom, label=lab, color=col)
            for x, (v, b) in enumerate(zip(vals, bottom)):
                if v >= 12:
                    ax.text(x, b + v / 2, str(v), ha="center", va="center", color="white", fontsize=9)
            bottom += vals
        ax.set_title(title)
        ax.set_ylabel("Số box")
        ax.legend(fontsize=8, loc="upper left")
        ax.set_ylim(0, bottom.max() * 1.35)
    ax = axes[2]
    width = 0.25
    # dataset không có box nhỏ (< 32x32) nên chỉ vẽ nhóm có ground truth
    bins = [(n, lab) for (n, _, _), lab in zip(SIZE_BINS, ["Nhỏ < 32²", "Vừa 32²–96²", "Lớn > 96²"])
            if sum(s["gt_" + n] for s in summaries) > 0]
    for i, s in enumerate(summaries):
        vals = [s["recall_" + n] or 0 for n, _ in bins]
        xs = np.arange(len(bins)) + (i - 1) * width
        ax.bar(xs, vals, width, label=f"Fold {s['fold']}")
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(bins)))
    ax.set_xticklabels([f"{lab}\n(n={sum(s['gt_' + n] for s in summaries)})" for n, lab in bins])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall (IoU 0.5, score ≥ 0.25)")
    ax.set_title("(c) Recall theo kích thước ground truth")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Đã ghi", path.relative_to(PROJECT_DIR))


def plot_per_video(video_rows, path):
    # video quá ít ảnh thì AP dao động mạnh, chỉ vẽ video có >= MIN_IMAGES ảnh val
    rows = [r for r in video_rows if r["num_images"] >= MIN_IMAGES]
    rows.sort(key=lambda r: (r["fold"], -r["map_50"]))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    colors = {1: "#1f77b4", 2: "#2ca02c", 3: "#d62728"}
    xs = np.arange(len(rows))
    ax.bar(xs, [r["map_50"] for r in rows], color=[colors[r["fold"]] for r in rows])
    ax.plot(xs, [r["recall"] for r in rows], "k.", markersize=8, label="Recall")
    for x, r in zip(xs, rows):
        ax.text(x, -0.03, str(r["num_images"]), ha="center", va="top", fontsize=7, color="gray")
    names = [r["video"].replace("_mp4", "") for r in rows]
    names = [n if len(n) <= 16 else n[:14] + ".." for n in names]
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_ylim(-0.08, 1.12)
    ax.set_ylabel("AP@0.5 / Recall")
    ax.set_title(f"AP@0.5 (cột) và Recall (chấm đen) theo video nguồn có ≥ {MIN_IMAGES} ảnh val; số xám là số ảnh")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    handles.append(plt.Line2D([], [], color="k", marker=".", ls="", markersize=8))
    ax.legend(handles, [f"Val fold {f}" for f in colors] + ["Recall"], fontsize=8, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Đã ghi", path.relative_to(PROJECT_DIR))


def draw_case(ax, image_id, file_name, gts, shown, title):
    """Vẽ GT (vàng nét đứt) và các box score >= 0.25: TP xanh lá, FP đỏ."""
    img = Image.open(IMAGE_DIR / file_name).convert("RGB")
    ax.imshow(img)
    for g in gts:
        x, y, w, h = g["bbox"]
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="yellow", lw=2, ls="--"))
        ax.text(x, y + h + 14, "GT " + CLASS_NAMES[g["category_id"]], color="black", fontsize=7,
                bbox=dict(facecolor="yellow", alpha=0.8, pad=1, lw=0))
    for p, ok in shown:
        x, y, w, h = p["bbox"]
        col = "#00cc44" if ok else "red"
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=col, lw=2))
        ax.text(x, max(y - 4, 10), f"{CLASS_NAMES[p['category_id']]} {p['score']:.2f}", color="white", fontsize=7,
                bbox=dict(facecolor=col, alpha=0.85, pad=1, lw=0))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_cases(cases, path):
    fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 4.6))
    for ax, case in zip(axes, cases):
        draw_case(ax, *case)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Đã ghi", path.relative_to(PROJECT_DIR))


def pick_cases(results, file_of):
    """Chọn tự động 4 ví dụ lỗi: bỏ sót, định vị lệch, FP nền score cao, FN do điểm thấp."""
    def shown_boxes(m, img):
        tp = [(t, True) for t in m["tp"] if t["image_id"] == img]
        fp = [(f, False) for f in m["fp"] if f["image_id"] == img]
        return tp + fp

    cases = []
    want = [("bo_sot", "Bỏ sót hoàn toàn"), ("dinh_vi_lech", "Định vị lệch")]
    for cause, label in want:
        best = None
        for fold, (m, _, gt_by_image) in results.items():
            for fn in m["fn"]:
                if fn["nguyen_nhan"] != cause:
                    continue
                n_err = sum(1 for f in m["fn"] if f["image_id"] == fn["image_id"])
                key = (n_err, fn["bbox"][2] * fn["bbox"][3])
                if best is None or key > best[0]:
                    best = (key, fold, fn)
        _, fold, fn = best
        m, _, gt_by_image = results[fold]
        img = fn["image_id"]
        cases.append((img, file_of[img], gt_by_image[img], shown_boxes(m, img),
                      f"({chr(97 + len(cases))}) {label}: GT {CLASS_NAMES[fn['category_id']]} (fold {fold})"))
    best = None
    for fold, (m, _, _) in results.items():
        for fp in m["fp"]:
            # chọn FP nền không chạm vào GT nào (IoU = 0) và có score cao nhất
            if fp["loai"] == "nen" and fp["iou"] == 0 and (best is None or fp["score"] > best[2]["score"]):
                best = (None, fold, fp)
    _, fold, fp = best
    m, _, gt_by_image = results[fold]
    cases.append((fp["image_id"], file_of[fp["image_id"]], gt_by_image[fp["image_id"]], shown_boxes(m, fp["image_id"]),
                  f"(c) FP nền score {fp['score']:.2f} (fold {fold})"))
    best = None
    for fold, (m, preds_by_image, _) in results.items():
        for fn in m["fn"]:
            if fn["nguyen_nhan"] == "diem_thap":
                same = [p for p in preds_by_image[fn["image_id"]]
                        if p["category_id"] == fn["category_id"] and p["score"] < SCORE_THR]
                iou = iou_xywh([p["bbox"] for p in same], [fn["bbox"]])[:, 0]
                p = same[int(np.argmax(np.where(iou >= IOU_THR, [q["score"] for q in same], -1)))]
                if best is None or p["score"] > best[2]["score"]:
                    best = (fn, fold, p)
    fn, fold, p = best
    m, _, gt_by_image = results[fold]
    img = fn["image_id"]
    cases.append((img, file_of[img], gt_by_image[img], shown_boxes(m, img) + [({**p}, False)],
                  f"(d) Điểm thấp: box đúng chỉ có score {p['score']:.2f} (fold {fold})"))
    return cases


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_json = json.loads(GT_PATH.read_text(encoding="utf-8"))
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(GT_PATH))
    file_of = {im["id"]: im["file_name"] for im in gt_json["images"]}
    video_of = load_video_map()

    summaries, video_rows, results = [], [], {}
    for fold in RUNS:
        summary, rows, m, preds_by_image, gt_by_image = analyse_fold(fold, coco_gt, gt_json, video_of, file_of)
        summaries.append(summary)
        video_rows += rows
        results[fold] = (m, preds_by_image, gt_by_image)
        print(f"Fold {fold}: mAP@0.5:0.95 {summary['map_50_95']}, TP/FP/FN {summary['tp']}/{summary['fp']}/{summary['fn']}")

    write_csv(summaries, OUT_DIR / "ssd300_error_summary.csv")
    write_csv(video_rows, OUT_DIR / "ssd300_errors_per_video.csv")
    plot_breakdown(summaries, FIG_DIR / "ssd300_error_breakdown.png")
    plot_per_video(video_rows, FIG_DIR / "ssd300_per_video.png")
    plot_cases(pick_cases(results, file_of), FIG_DIR / "ssd300_error_cases.png")


if __name__ == "__main__":
    main()
