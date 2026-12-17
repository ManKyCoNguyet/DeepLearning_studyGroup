"""CV-10 - Hình ví dụ người nhỏ của SSD300 trên Test: hàng trên phát hiện đúng, hàng dưới bỏ sót (owner: Danh).

Cách chạy (đứng ở thư mục PROJECT của repo):
    python <file này> --res <thư mục kết quả CV-10> --gt "Bổ sung/test_gt.json" --fold 2
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

COLORS = {0: "#e53935", 1: "#1e88e5"}     # đỏ Drowning, xanh Swimming
NAMES = {0: "D", 1: "S"}


def pick(cases, matched, n=4):
    """Chọn n ca, mỗi video tối đa 1 ca để hình đa dạng."""
    out, seen = [], set()
    for c in sorted(cases, key=lambda c: float(c["area"])):
        video = c["file_name"].split("_mp4")[0]
        if (c["matched"] == "True") == matched and video not in seen:
            out.append(c)
            seen.add(video)
        if len(out) == n:
            break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--fold", type=int, default=2)
    p.add_argument("--images", default="data/raw/images")
    args = p.parse_args()

    gt = json.load(open(args.gt, encoding="utf-8"))
    dets = json.load(open(f"{args.res}/test_predictions_ssd300_fold{args.fold}.json"))
    cases = list(csv.DictReader(open(f"{args.res}/cv10_ssd300_small_cases_fold{args.fold}.csv", encoding="utf-8")))
    gts, preds = {}, {}
    for a in gt["annotations"]:
        gts.setdefault(a["image_id"], []).append(a)
    for d in dets:
        if d["score"] >= 0.25:
            preds.setdefault(d["image_id"], []).append(d)

    rows = [pick(cases, True), pick(cases, False)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    for r, row in enumerate(rows):
        for c in range(4):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c >= len(row):
                ax.axis("off")
                continue
            case = row[c]
            image_id = int(case["image_id"])
            image = Image.open(os.path.join(args.images, case["file_name"])).convert("RGB")
            x, y, w, h = json.loads(case["bbox"])
            cx, cy = x + w / 2, y + h / 2
            half = max(110, max(w, h) * 0.9)          # cắt quanh người nhỏ cho dễ nhìn
            x0, y0 = max(0, cx - half), max(0, cy - half)
            x1, y1 = min(640, cx + half), min(640, cy + half)
            ax.imshow(image.crop((int(x0), int(y0), int(x1), int(y1))))
            for a in gts.get(image_id, []):
                bx, by, bw, bh = a["bbox"]
                lw = 2.6 if a["id"] == int(case["ann_id"]) else 1.2
                ax.add_patch(patches.Rectangle((bx - x0, by - y0), bw, bh, fill=False, linestyle="--",
                                               edgecolor=COLORS[a["category_id"]], linewidth=lw))
            for d in preds.get(image_id, []):
                bx, by, bw, bh = d["bbox"]
                ax.add_patch(patches.Rectangle((bx - x0, by - y0), bw, bh, fill=False,
                                               edgecolor=COLORS[d["category_id"]], linewidth=2.0))
                ax.text(bx - x0 + 2, by - y0 + 12, f"{NAMES[d['category_id']]} {d['score']:.2f}", color="white",
                        fontsize=8, clip_on=True,
                        bbox=dict(facecolor=COLORS[d["category_id"]], alpha=0.8, pad=1, edgecolor="none"))
            ax.set_xlim(0, x1 - x0)
            ax.set_ylim(y1 - y0, 0)
            short = case["file_name"].split("_jpg")[0][:26]
            label = "Đúng" if r == 0 else case["fn_type"]
            ax.set_title(f"{short}\n{case['class']}, {float(case['area']):.0f} px², {label}", fontsize=9)
    axes[0, 0].set_ylabel("Phát hiện đúng", fontsize=12)
    axes[1, 0].set_ylabel("Bỏ sót", fontsize=12)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.02, wspace=0.08, hspace=0.25)
    for ext in ["png", "pdf"]:
        fig.savefig(f"{args.res}/cv10_ssd300_small_examples_fold{args.fold}.{ext}", dpi=150)
    print([c["file_name"][:30] for row in rows for c in row])


if __name__ == "__main__":
    main()
