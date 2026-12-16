"""XAI & Phân tích nguồn Gradient đa tầng (FPN + ResNet-50) cho Faster R-CNN (CV-08).

Chạy trên bộ 10 ảnh kiểm thử khó từ CV-05 (CV05_test_xAI), xuất:
    - cv08_xai_results/cv08_individual_xai/*.png (300 DPI)
    - cv08_xai_results/cv08_faster_rcnn_gradcam_grid_10imgs.{png,pdf} (2x5, 300 DPI)
    - cv08_xai_results/cv08_faster_rcnn_fpn_rpn_mechanism.{png,pdf} (4x4, 300 DPI)
    - cv08_xai_results/cv08_xai_summary.csv & cv08_faster_rcnn_xai_outputs.zip
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
import yaml

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300

CLASS_NAMES = {0: "Drowning", 1: "Swimming"}
PRED_COLORS = {0: "#FF2A2A", 1: "#00B4FF"}
GT_COLOR = "#00E676"


def resolve_inputs(
    input_root: Path,
    work_dir: Path,
    cv05_images: str | None = None,
    ckpt_path: str | None = None,
) -> Tuple[Path, Path | None, Path]:
    """Dò tìm src/, configs/, CV05_test_xAI và checkpoint best_map.pt."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    src_dirs = [p for p in input_root.rglob("src") if p.is_dir() and (p / "models/faster_rcnn.py").exists()]
    cfg_dirs = [p for p in input_root.rglob("configs") if p.is_dir() and (p / "selected").exists()]
    assert src_dirs and cfg_dirs, f"Không tìm thấy src/ hoặc configs/ trong {input_root}"

    shutil.copytree(src_dirs[0], work_dir / "src")
    shutil.copytree(cfg_dirs[0], work_dir / "configs")
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))

    img_dir = Path(cv05_images) if cv05_images else Path("/kaggle/input/datasets/tuytnghi/cv05-test-xai/CV05_test_xAI/images")
    if not img_dir.exists():
        found = [p for p in input_root.rglob("images") if "cv05" in str(p).lower()]
        assert found, "Không tìm thấy thư mục CV05_test_xAI/images!"
        img_dir = found[0]
    lbl_dir = img_dir.parent / "labels" if (img_dir.parent / "labels").is_dir() else None

    ckpt = Path(ckpt_path) if ckpt_path else Path("/kaggle/input/datasets/tuytnghi/epochn08/epoch/best_map.pt")
    if not ckpt.exists():
        found_ckpt = list(input_root.rglob("best_map.pt"))
        assert found_ckpt, "Không tìm thấy checkpoint best_map.pt!"
        ckpt = found_ckpt[0]

    return img_dir, lbl_dir, ckpt


def load_faster_rcnn_core(work_dir: Path, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    """Nạp cấu hình và trích xuất module core FasterRCNN (backbone + roi_heads)."""
    cfg: dict = {}
    for rel in ("configs/common/default.yaml", "configs/baselines/faster_rcnn.yaml", "configs/selected/faster_rcnn_best.yaml"):
        p = work_dir / rel
        if p.exists():
            part = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            for k, v in part.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
    cfg.setdefault("model", {})["pretrained"] = "none"

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    try:
        from src.models.faster_rcnn import build_faster_rcnn
        adapter = build_faster_rcnn(cfg)
        adapter.load_state_dict(state_dict)
        adapter.to(device).eval()
        for _, m in adapter.named_modules():
            if hasattr(m, "backbone") and hasattr(m, "roi_heads"):
                return m
    except Exception as e:
        print(f"Fallback nạp trực tiếp torchvision FasterRCNN ({e})")

    core = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=3,
        min_size=640, max_size=640, box_score_thresh=0.001, box_nms_thresh=0.5, box_detections_per_img=100,
    )
    core.load_state_dict({k.replace("model.", "", 1): v for k, v in state_dict.items()})
    return core.to(device).eval()


def build_coco_gt_fallback(input_root: Path) -> Dict[str, List[Tuple[int, List[float]]]]:
    """Dự phòng đọc GT từ annotations_coco.json nếu thư mục labels/ không đi kèm."""
    coco_files = list(input_root.rglob("annotations_coco.json"))
    if not coco_files:
        return {}
    coco = json.loads(coco_files[0].read_text(encoding="utf-8"))
    id_to_name = {int(im["id"]): Path(im["file_name"]).name for im in coco["images"]}
    gt_map: Dict[str, List[Tuple[int, List[float]]]] = {}
    for ann in coco["annotations"]:
        x, y, w, h = map(float, ann["bbox"])
        gt_map.setdefault(id_to_name[int(ann["image_id"])], []).append((int(ann["category_id"]), [x, y, x + w, y + h]))
    return gt_map


def read_gt_boxes(img_path: Path, lbl_dir: Path | None, coco_fallback: dict, img_w: int, img_h: int) -> List[Tuple[int, List[float]]]:
    if lbl_dir is not None:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            boxes = []
            for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cid = int(float(parts[0]))
                    cx, cy, w, h = map(float, parts[1:5])
                    boxes.append((cid, [(cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h]))
            return boxes
    return coco_fallback.get(img_path.name, [])


def overlay_heatmap(img_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    hm_color = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_rgb, 1.0 - alpha, hm_color, alpha, 0)


def draw_boxes_on_ax(ax, gt_boxes, det_boxes, det_labels, det_scores, img_h: int = 640) -> None:
    for cid, (x1, y1, x2, y2) in gt_boxes:
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor=GT_COLOR, facecolor="none", linestyle="--"))
        ax.text(x1, max(12, y1 - 4), f"GT:{CLASS_NAMES[cid][:5]}", color="black", fontsize=6.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor=GT_COLOR, alpha=0.85, edgecolor="none"))
    for (x1, y1, x2, y2), cid, sc in zip(det_boxes, det_labels, det_scores):
        col = PRED_COLORS[int(cid)]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.0, edgecolor=col, facecolor="none"))
        ax.text(x1, min(img_h - 8, y2 + 11), f"{CLASS_NAMES[int(cid)]} {sc:.2f}", color="white", fontsize=6.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor=col, alpha=0.9, edgecolor="none"))


def compute_gradcam_and_fpn(core_model: torch.nn.Module, captured_feats: dict, img_rgb: np.ndarray, device: torch.device, score_thresh: float = 0.25):
    H, W = img_rgb.shape[:2]
    captured_feats.clear()
    core_model.zero_grad()

    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).to(device).requires_grad_(True)
    out = core_model([img_tensor])[0]

    fg_mask = out["labels"] > 0
    boxes_fg = out["boxes"][fg_mask]
    labels_fg = out["labels"][fg_mask] - 1
    scores_fg = out["scores"][fg_mask]

    keep = scores_fg >= score_thresh
    if keep.sum() > 0:
        target_obj = scores_fg[keep].sum()
        det_boxes = boxes_fg[keep].detach().cpu().numpy()
        det_labels = labels_fg[keep].detach().cpu().numpy()
        det_scores = scores_fg[keep].detach().cpu().numpy()
    elif len(scores_fg) > 0:
        target_obj = scores_fg[0]
        det_boxes, det_labels, det_scores = np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0,))
    else:
        target_obj = None
        det_boxes, det_labels, det_scores = np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0,))

    if target_obj is not None:
        target_obj.backward()

    fused_cam = np.zeros((H, W), dtype=np.float32)
    for lvl, w in [("P2", 0.35), ("P3", 0.30), ("P4", 0.20), ("layer4", 0.15)]:
        feat = captured_feats.get(lvl)
        if feat is None:
            continue
        if feat.grad is not None:
            cam = F.relu((feat.grad.mean(dim=(2, 3), keepdim=True) * feat).sum(dim=1, keepdim=True))
        else:
            cam = F.relu(feat.mean(dim=1, keepdim=True))
        cam_np = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        fused_cam += w * cam_np

    if fused_cam.max() > fused_cam.min():
        fused_cam = (fused_cam - fused_cam.min()) / (fused_cam.max() - fused_cam.min() + 1e-8)

    fpn_maps = {}
    for lvl in ("P2", "P3"):
        energy = torch.norm(captured_feats[lvl].detach(), p=2, dim=1, keepdim=True)
        e_up = F.interpolate(energy, size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        fpn_maps[lvl] = (e_up - e_up.min()) / (e_up.max() - e_up.min() + 1e-8)

    return fused_cam, fpn_maps, det_boxes, det_labels, det_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy XAI Grad-CAM & FPN Mechanism cho Faster R-CNN (CV-08)")
    parser.add_argument("--input-root", type=str, default="/kaggle/input")
    parser.add_argument("--working-root", type=str, default="/kaggle/working")
    parser.add_argument("--cv05-images", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    args = parser.parse_args()

    input_root = Path(args.input_root)
    working_root = Path(args.working_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_dir, lbl_dir, ckpt_path = resolve_inputs(input_root, working_root / "project_cv08", args.cv05_images, args.ckpt)
    core_model = load_faster_rcnn_core(working_root / "project_cv08", ckpt_path, device)
    coco_fallback = {} if lbl_dir is not None else build_coco_gt_fallback(input_root)

    captured_feats: dict = {}

    def hook_body(_, __, out):
        feat = out["3"]
        if feat.requires_grad:
            feat.retain_grad()
        captured_feats["layer4"] = feat

    def hook_fpn(_, __, out):
        for k, name in [("0", "P2"), ("1", "P3"), ("2", "P4"), ("3", "P5")]:
            if k in out:
                feat = out[k]
                if feat.requires_grad:
                    feat.retain_grad()
                captured_feats[name] = feat

    h1 = core_model.backbone.body.register_forward_hook(hook_body)
    h2 = core_model.backbone.fpn.register_forward_hook(hook_fpn)

    out_dir = working_root / "cv08_xai_results"
    indiv_dir = out_dir / "cv08_individual_xai"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    indiv_dir.mkdir(parents=True, exist_ok=True)

    img_paths = sorted([f for f in img_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    print(f"[CV-08] Chạy Grad-CAM trên {len(img_paths)} ảnh từ {img_dir}...")

    records, summary_rows = [], []
    for idx, img_path in enumerate(img_paths):
        img_rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        H, W = img_rgb.shape[:2]
        gt_boxes = read_gt_boxes(img_path, lbl_dir, coco_fallback, W, H)
        cam, fpn_maps, det_boxes, det_labels, det_scores = compute_gradcam_and_fpn(core_model, captured_feats, img_rgb, device)
        blended = overlay_heatmap(img_rgb, cam)

        base = img_path.name.split("_jpg.rf.")[0].split(".jpg")[0]
        title = f"#{idx+1:02d} | {base[:24] + '..' if len(base) > 26 else base}"

        fig_s, ax_s = plt.subplots(figsize=(5, 5), dpi=300)
        ax_s.imshow(blended)
        draw_boxes_on_ax(ax_s, gt_boxes, det_boxes, det_labels, det_scores, img_h=H)
        ax_s.set_title(title, fontsize=9.5, fontweight="bold")
        ax_s.axis("off")
        fig_s.savefig(indiv_dir / f"{idx+1:02d}_{img_path.stem}_gradcam.png", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig_s)

        records.append({
            "title": title, "img_rgb": img_rgb, "H": H, "blended": blended,
            "fpn_p2": overlay_heatmap(img_rgb, fpn_maps["P2"]),
            "fpn_p3": overlay_heatmap(img_rgb, fpn_maps["P3"]),
            "gt_boxes": gt_boxes, "det_boxes": det_boxes, "det_labels": det_labels, "det_scores": det_scores,
        })
        summary_rows.append({
            "stt": idx + 1,
            "file_name": img_path.name,
            "num_gt": len(gt_boxes),
            "gt_classes": ", ".join(CLASS_NAMES[c] for c, _ in gt_boxes) if gt_boxes else "N/A",
            "num_pred_025": len(det_boxes),
            "pred_details": "; ".join(f"{CLASS_NAMES[int(c)]}({s:.2f})" for c, s in zip(det_labels, det_scores)) if len(det_boxes) else "None (>=0.25)",
            "max_gradcam": round(float(cam.max()), 4),
            "mean_gradcam": round(float(cam.mean()), 4),
        })

    h1.remove()
    h2.remove()

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "cv08_xai_summary.csv", index=False, encoding="utf-8-sig")

    # Lưới 10 ảnh Grad-CAM (2x5)
    ncols = 5
    nrows = max(1, int(np.ceil(len(records) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 4.3 * nrows), dpi=300)
    for ax, rec in zip(axes.flat, records):
        ax.imshow(rec["blended"])
        draw_boxes_on_ax(ax, rec["gt_boxes"], rec["det_boxes"], rec["det_labels"], rec["det_scores"], img_h=rec["H"])
        ax.set_title(rec["title"], fontsize=9, fontweight="bold", pad=4)
        ax.axis("off")
    for ax in axes.flat[len(records):]:
        ax.axis("off")

    fig.legend(
        handles=[
            patches.Patch(edgecolor=GT_COLOR, facecolor="none", linestyle="--", linewidth=2, label="Ground Truth (GT)"),
            patches.Patch(edgecolor=PRED_COLORS[0], facecolor="none", linewidth=2, label="Dự đoán: Drowning (≥0.25)"),
            patches.Patch(edgecolor=PRED_COLORS[1], facecolor="none", linewidth=2, label="Dự đoán: Swimming (≥0.25)"),
        ],
        loc="lower center", ncol=3, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.01),
    )
    plt.suptitle("Trực quan hóa Grad-CAM đa tầng (FPN + ResNet-50) của Faster R-CNN trên 10 ảnh CV05_test_xAI", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_dir / "cv08_faster_rcnn_gradcam_grid_10imgs.png", dpi=300)
    fig.savefig(out_dir / "cv08_faster_rcnn_gradcam_grid_10imgs.pdf")
    plt.close(fig)

    # Lưới phân tích cơ chế FPN + RPN (4x4)
    scored_idx = sorted(
        range(len(records)),
        key=lambda i: (any(c == 0 for c, _ in records[i]["gt_boxes"]), len(records[i]["det_boxes"]) == 0, len(records[i]["gt_boxes"])),
        reverse=True,
    )[:min(4, len(records))]
    scored_idx.sort()

    col_headers = ["Ảnh gốc + GT & Dự đoán", "Bản đồ đặc trưng FPN P2 (160×160)", "Bản đồ đặc trưng FPN P3 (80×80)", "Grad-CAM (Nguồn Gradient RoI Head)"]
    fig2, axes2 = plt.subplots(len(scored_idx), 4, figsize=(15, 3.6 * len(scored_idx)), dpi=300)
    if len(scored_idx) == 1:
        axes2 = np.array(axes2).reshape(1, 4)
    for r_idx, img_idx in enumerate(scored_idx):
        rec = records[img_idx]
        for c_idx, panel in enumerate([rec["img_rgb"], rec["fpn_p2"], rec["fpn_p3"], rec["blended"]]):
            ax = axes2[r_idx, c_idx]
            ax.imshow(panel)
            if c_idx in (0, 3):
                draw_boxes_on_ax(ax, rec["gt_boxes"], rec["det_boxes"], rec["det_labels"], rec["det_scores"], img_h=rec["H"])
            if r_idx == 0:
                ax.set_title(col_headers[c_idx], fontsize=10, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(rec["title"], fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("Phân tích nguồn Gradient và cơ chế lọc nền đa tầng FPN + RPN của Faster R-CNN", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig2.savefig(out_dir / "cv08_faster_rcnn_fpn_rpn_mechanism.png", dpi=300)
    fig2.savefig(out_dir / "cv08_faster_rcnn_fpn_rpn_mechanism.pdf")
    plt.close(fig2)

    zip_path = working_root / "cv08_faster_rcnn_xai_outputs.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out_dir.parent))

    print("\n=== KẾT QUẢ TỔNG HỢP CV-08 ===")
    print(df_summary[["stt", "file_name", "gt_classes", "pred_details"]].to_string(index=False))
    print(f"\n[HOÀN TẤT CV-08] Đã nén toàn bộ kết quả tại: {zip_path}")


if __name__ == "__main__":
    main()
