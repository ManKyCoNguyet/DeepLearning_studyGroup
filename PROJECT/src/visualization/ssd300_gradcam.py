"""CV-07 - Grad-CAM đa tầng cho SSD300 (owner: Danh).

Ý tưởng:
- SSD300 dự đoán trên 6 feature map: conv4_3 (38x38), fc7 (19x19) và 4 tầng extra (10, 5, 3, 1).
- Mỗi hộp dự đoán đến từ đúng 1 default box (anchor) ở 1 tầng.
- Lấy logit của lớp được dự đoán tại anchor đó, backward về từng feature map,
  rồi tính Grad-CAM: trọng số kênh = trung bình gradient, cam = ReLU(tổng trọng số * feature map).
- Tầng sâu hơn tầng của anchor sẽ có gradient bằng 0 (vì tầng sâu được tính từ tầng nông).

Cách chạy (đứng ở thư mục PROJECT của repo):
    python src/visualization/ssd300_gradcam.py --images <thư mục 10 ảnh CV-05> --gt <test_gt.json> --out reports/xai_ssd300_cv07
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

LEVEL_NAMES = ["conv4_3", "fc7", "conv8_2", "conv9_2", "conv10_2", "conv11_2"]
CLASS_NAMES = ["Drowning", "Swimming"]
IMAGE_SIZE = 300
SCORE_THRESHOLD = 0.25   # cùng ngưỡng với evaluator (PR_SCORE_THRESHOLD)


def load_image(path):
    """Giống transform val: resize 300x300 bilinear, đưa về [0, 1], không normalize."""
    image = Image.open(path).convert("RGB")
    small = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.array(small)).permute(2, 0, 1).float() / 255.0
    return image, x


def level_of_anchor(idx, level_sizes):
    """Trả về tầng chứa anchor thứ idx (anchor được xếp lần lượt theo 6 tầng)."""
    start = 0
    for level, size in enumerate(level_sizes):
        if idx < start + size:
            return level
        start += size
    return len(level_sizes) - 1


def run_one_image(ssd, x):
    """Chạy SSD từng bước để giữ lại feature map và logit của từng anchor."""
    images, _ = ssd.transform([x])

    # conv4_3 đưa vào head là bản đã L2Norm, còn các tầng sau được tính từ bản CHƯA L2Norm.
    # Nên lấy bản chưa L2Norm (qua hook) để gradient từ mọi tầng đều chảy về conv4_3.
    saved = {}
    hook = ssd.backbone.features.register_forward_hook(lambda m, i, o: saved.update(conv4_3=o))
    features = ssd.backbone(images.tensors)
    hook.remove()
    features = list(features.values())
    head = ssd.head(features)
    anchors = ssd.anchor_generator(images, features)
    # hậu xử lý giống lúc suy luận: softmax, lọc score, NMS
    detections = ssd.postprocess_detections(head, anchors, images.image_sizes)[0]

    cam_maps = [saved["conv4_3"]] + features[1:]
    for f in cam_maps:
        f.retain_grad()
    return cam_maps, features, head, anchors[0], detections


def find_anchor(ssd, head, anchors, box, label, score):
    """Tìm anchor đã sinh ra hộp này: hộp giải mã trùng khớp và score bằng nhau."""
    decoded = ssd.box_coder.decode_single(head["bbox_regression"][0].detach(), anchors)
    decoded = decoded.clamp(0, IMAGE_SIZE)
    scores = F.softmax(head["cls_logits"][0].detach(), dim=-1)[:, label]
    diff = (decoded - box).abs().sum(dim=1) + (scores - score).abs() * 1000
    return int(diff.argmin())


def grad_cam(features, logit):
    """Grad-CAM cho cả 6 tầng ứng với một logit."""
    for f in features:
        if f.grad is not None:
            f.grad = None
    logit.backward(retain_graph=True)
    cams = []
    for f in features:
        g = f.grad
        if g is None or g.abs().sum() == 0:
            cams.append(None)       # tầng sâu hơn anchor, không có gradient
            continue
        weights = g[0].mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * f[0]).sum(dim=0)).detach()
        cams.append(cam)
    return cams


def upsample(cam, size=640):
    """Phóng cam lên kích thước ảnh gốc, chuẩn hóa về [0, 1]."""
    cam = F.interpolate(cam[None, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.cpu().numpy()


def mass_in_box(cam, box):
    """Tỷ lệ khối cam nằm trong khung (cam đã ở kích thước 640)."""
    total = cam.sum()
    if total <= 0:
        return float("nan")
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    return float(cam[max(y1, 0):y2, max(x1, 0):x2].sum() / total)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", default=".", help="thư mục PROJECT của repo")
    p.add_argument("--checkpoint", default="experiments/ssd300/rq1/ssd300_rq1_f2_s42_20261125-085445/best.pt")
    p.add_argument("--images", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--out", default="reports/xai_ssd300_cv07")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    sys.path.insert(0, os.path.abspath(args.project))
    from src.models.ssd300 import build_ssd300
    from src.training.checkpoint import load_checkpoint

    model = build_ssd300({"pretrained": None})
    ckpt = load_checkpoint(os.path.join(args.project, args.checkpoint), model=model, map_location=args.device)
    model.to(args.device).eval()
    ssd = model.model
    print("checkpoint epoch", ckpt.get("epoch"), "val mAP", ckpt.get("best_metric"))

    num_per_loc = ssd.anchor_generator.num_anchors_per_location()

    gt = json.load(open(args.gt, encoding="utf-8"))
    name_to_id = {im["file_name"]: im["id"] for im in gt["images"]}
    gt_by_image = {}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        gt_by_image.setdefault(a["image_id"], []).append(([x, y, x + w, y + h], a["category_id"]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, results = [], []
    scale = 640 / IMAGE_SIZE

    for name in sorted(os.listdir(args.images)):
        image, x = load_image(os.path.join(args.images, name))
        x = x.to(args.device)
        cam_maps, features, head, anchors, det = run_one_image(ssd, x)
        level_sizes = [f.shape[-1] * f.shape[-2] * n for f, n in zip(features, num_per_loc)]
        det = {k: v.detach() for k, v in det.items()}

        keep = det["scores"] >= SCORE_THRESHOLD
        below = False
        if keep.sum() == 0:            # không có hộp nào qua ngưỡng thì lấy hộp cao nhất
            keep = det["scores"] == det["scores"].max()
            below = True

        gts = gt_by_image.get(name_to_id[name], [])
        preds, cam_sum = [], [None] * 6
        for box, label, score in zip(det["boxes"][keep], det["labels"][keep], det["scores"][keep]):
            label, score = int(label), float(score)
            idx = find_anchor(ssd, head, anchors, box.detach(), label, score)
            level = level_of_anchor(idx, level_sizes)
            cams = grad_cam(cam_maps, head["cls_logits"][0, idx, label])
            box640 = (box.detach().cpu().numpy() * scale).tolist()

            best_iou, best_cls = 0.0, None
            for g, c in gts:
                v = iou(box640, g)
                if v > best_iou:
                    best_iou, best_cls = v, c
            if best_iou >= 0.5:
                status = "Đúng" if best_cls == label - 1 else "Nhầm lớp"
            else:
                status = "Báo nhầm (FP)"

            row = {"image": name, "n_gt": len(gts), "label": CLASS_NAMES[label - 1], "score": round(score, 4),
                   "level": LEVEL_NAMES[level], "anchor": idx,
                   "box_area_frac": round((box640[2] - box640[0]) * (box640[3] - box640[1]) / 640 ** 2, 4), "iou_gt": round(best_iou, 3), "status": status,
                   "below_threshold": below}
            for k in range(6):
                if cams[k] is None:
                    row["in_box_" + LEVEL_NAMES[k]] = ""
                    continue
                up = upsample(cams[k])
                row["in_box_" + LEVEL_NAMES[k]] = round(mass_in_box(up, box640), 4)
                cam_sum[k] = up if cam_sum[k] is None else np.maximum(cam_sum[k], up)
            rows.append(row)
            preds.append((box640, label - 1, score, LEVEL_NAMES[level]))

        # đếm người thật bị bỏ sót (không có dự đoán nào IoU >= 0.5)
        # ảnh không có hộp nào qua ngưỡng 0.25 thì coi như bỏ sót hết
        missed = len(gts) if below else sum(1 for g, c in gts if all(iou(g, b) < 0.5 for b, _, _, _ in preds))
        results.append({"image": name, "gts": gts, "preds": preds, "cams": cam_sum, "missed": missed,
                        "below": below})
        print(name[:35], "pred", len(preds), "missed", missed)

    with open(out / "cv07_ssd300_gradcam_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    draw_grids(results, args.images, out)


def draw_grids(results, image_dir, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    colors = {0: "#e53935", 1: "#1e88e5"}      # đỏ Drowning, xanh Swimming
    cols = [("Ảnh, GT (nét đứt) và dự đoán", None), ("Grad-CAM conv4_3 (38×38)", 0),
            ("Grad-CAM fc7 (19×19)", 1), ("Grad-CAM conv8_2 (10×10)", 2)]

    def one_grid(items, path):
        fig, axes = plt.subplots(len(items), 4, figsize=(16, 4.1 * len(items)))
        if len(items) == 1:
            axes = axes[None]
        for r, (i, res) in enumerate(items):
            image = np.array(Image.open(os.path.join(image_dir, res["image"])).convert("RGB"))
            for c, (title, level) in enumerate(cols):
                ax = axes[r, c]
                ax.imshow(image)
                if level is not None:
                    cam = res["cams"][level]
                    if cam is None:
                        ax.text(320, 320, "không có gradient", ha="center", color="white", fontsize=11,
                                bbox=dict(facecolor="black", alpha=0.6))
                    else:
                        ax.imshow(cam, cmap="jet", alpha=0.5, vmin=0, vmax=1)
                        if cam.max() == 0:     # gradient có nhưng tổng có trọng số âm, ReLU cắt về 0
                            ax.text(320, 320, "CAM = 0 sau ReLU", ha="center", color="white", fontsize=11,
                                    bbox=dict(facecolor="black", alpha=0.6))
                for g, cls in res["gts"]:
                    ax.add_patch(patches.Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False,
                                                   edgecolor=colors[cls], linestyle="--", linewidth=1.6))
                used = []      # vị trí chữ đã vẽ, để 2 hộp gần nhau không bị chữ đè lên nhau
                for b, cls, s, lv in res["preds"]:
                    ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                                   edgecolor=colors[cls], linewidth=2.2))
                    if c == 0:
                        ty = max(b[1] - 6, 12)
                        while any(abs(ty - uy) < 22 and abs(b[0] - ux) < 150 for ux, uy in used):
                            ty += 24
                        used.append((b[0], ty))
                        ax.text(b[0], ty, f"{CLASS_NAMES[cls][0]} {s:.2f} ({lv})", color="white",
                                fontsize=9, bbox=dict(facecolor=colors[cls], alpha=0.85, pad=1, edgecolor="none"))
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(title, fontsize=12)
                if c == 0:
                    short = res["image"].split("_jpg")[0][:28]
                    note = " (dưới ngưỡng)" if res["below"] else ""
                    ax.set_ylabel(f"{i + 1}. {short}{note}", fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    items = list(enumerate(results))
    one_grid(items[:5], out / "cv07_ssd300_gradcam_a.png")
    one_grid(items[5:], out / "cv07_ssd300_gradcam_b.png")
    one_grid(items, out / "cv07_ssd300_gradcam_grid.png")
    one_grid(items, out / "cv07_ssd300_gradcam_grid.pdf")
    # 4 ca cho slide: đúng lớp, báo nhầm vạch bơi, hộp lớn trùm bọt nước, bỏ sót người nhỏ
    one_grid([items[2], items[3], items[4], items[6]], out / "cv07_ssd300_gradcam_4ca.png")


if __name__ == "__main__":
    main()
