"""Đánh giá hiệu năng phát hiện vật thể nhỏ (Small < Q1) trên tập Test cho Faster R-CNN (CV-10).

Thực hiện:
    - Nạp CV10_GT/test_gt.json (203 ảnh Test, 244 BBox) và ngưỡng Q1 từ CV-01
    - Chạy suy luận mô hình Faster R-CNN (best_map.pt) và xuất COCO results JSON
    - Tính AP_all@0.5, AP_small@0.5:0.95, AP_small@0.5, AP_medium, AP_large, AR_small (COCOeval)
    - Tính Precision_small, Recall_small, F1_small tại IoU >= 0.50 (conf >= 0.25 và >= 0.50)
    - Xuất bảng CSV chi tiết, bảng báo cáo 9 cột và ảnh minh họa TP/FN vật thể nhỏ (300 DPI)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300


def find_file(search_roots: List[Path], patterns: List[str], prefer_keywords: Tuple[str, ...] = ()) -> Optional[Path]:
    candidates = [p for r in search_roots if r.exists() for pat in patterns for p in r.rglob(pat) if p.is_file()]
    if not candidates:
        return None
    for kw in prefer_keywords:
        matched = [p for p in candidates if kw.lower() in str(p).lower()]
        if matched:
            return matched[0]
    return candidates[0]


def load_faster_rcnn_model(cfg_dirs: List[Path], ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, bool, object]:
    cfg: dict = {}
    if cfg_dirs:
        for rel in ("common/default.yaml", "baselines/faster_rcnn.yaml", "selected/faster_rcnn_best.yaml"):
            p = cfg_dirs[0] / rel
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
    ckpt_epoch = ckpt.get("epoch", "NA") if isinstance(ckpt, dict) else "NA"
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    try:
        from src.models.faster_rcnn import build_faster_rcnn
        model = build_faster_rcnn(cfg)
        model.load_state_dict(state_dict)
        return model.to(device).eval(), True, ckpt_epoch
    except Exception as e:
        print(f"Fallback nạp trực tiếp torchvision FasterRCNN ({e})")
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=3,
            min_size=640, max_size=640, box_score_thresh=0.001, box_nms_thresh=0.5, box_detections_per_img=100,
        )
        model.load_state_dict({k.replace("model.", "", 1): v for k, v in state_dict.items()}, strict=True)
        return model.to(device).eval(), False, ckpt_epoch


def compute_coco_ap_by_size(coco_gt: COCO, coco_dt, area_rng: list, cat_ids: Optional[List[int]] = None):
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.areaRng = [list(r) for r in area_rng]
    if cat_ids is not None:
        ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    ap_s, ap_m, ap_l, ar_s = float(ev.stats[3]), float(ev.stats[4]), float(ev.stats[5]), float(ev.stats[9])

    ev50 = COCOeval(coco_gt, coco_dt, "bbox")
    ev50.params.areaRng = [list(r) for r in area_rng]
    ev50.params.iouThrs = np.array([0.50])
    if cat_ids is not None:
        ev50.params.catIds = cat_ids
    ev50.evaluate()
    ev50.accumulate()
    ev50.summarize()
    return float(ev50.stats[0]), ap_s, float(ev50.stats[3]), ap_m, ap_l, ar_s


def compute_prf_small(
    coco_gt: COCO,
    test_img_ids: List[int],
    preds_by_img: Dict[int, list],
    cat_id_to_name: Dict[int, str],
    small_max_area: float,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
    cat_filter: Optional[int] = None,
):
    """Khớp 1-1 tham lam theo score giảm dần (IoU >= 0.50) trên toàn bộ GT cùng class."""
    tp_small = fn_small = fp_small = 0
    tp_cases, fn_cases = [], []

    for img_id in test_img_ids:
        gt_anns_img = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id]))
        preds_img = [p for p in preds_by_img.get(img_id, []) if p["score"] >= conf_thresh]

        for cid in sorted(cat_id_to_name.keys()):
            if cat_filter is not None and cid != cat_filter:
                continue
            gts_c = [a for a in gt_anns_img if int(a["category_id"]) == cid]
            preds_c = sorted([p for p in preds_img if p["category_id"] == cid], key=lambda x: x["score"], reverse=True)

            matched_gt = [False] * len(gts_c)
            matched_score = [0.0] * len(gts_c)
            matched_iou = [0.0] * len(gts_c)

            if gts_c:
                gt_boxes = torch.tensor(
                    [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in gts_c],
                    dtype=torch.float32,
                )
                for p in preds_c:
                    ious = box_iou(torch.tensor([p["xyxy"]], dtype=torch.float32), gt_boxes)[0]
                    best_iou, best_idx = float(ious.max()), int(ious.argmax())
                    if best_iou >= iou_thresh and not matched_gt[best_idx]:
                        matched_gt[best_idx] = True
                        matched_score[best_idx] = p["score"]
                        matched_iou[best_idx] = best_iou
                    elif float(p["area"]) < small_max_area:
                        fp_small += 1
            else:
                fp_small += sum(1 for p in preds_c if float(p["area"]) < small_max_area)

            for idx_g, a in enumerate(gts_c):
                if float(a["area"]) < small_max_area:
                    rec = {
                        "image_id": img_id,
                        "file_name": Path(coco_gt.loadImgs([img_id])[0]["file_name"]).name,
                        "ann_id": int(a["id"]),
                        "category_id": cid,
                        "class_name": cat_id_to_name[cid],
                        "area": round(float(a["area"]), 2),
                        "q1_small_threshold_px2": small_max_area,
                        "bbox_xywh": a["bbox"],
                        "matched": matched_gt[idx_g],
                        "pred_score": round(matched_score[idx_g], 4),
                        "iou": round(matched_iou[idx_g], 4),
                    }
                    if matched_gt[idx_g]:
                        tp_small += 1
                        tp_cases.append(rec)
                    else:
                        fn_small += 1
                        fn_cases.append(rec)

    tot_s = tp_small + fn_small
    prec_s = (tp_small / (tp_small + fp_small)) if (tp_small + fp_small) > 0 else 0.0
    rec_s = (tp_small / tot_s) if tot_s > 0 else float("nan")
    f1_s = (2 * prec_s * rec_s / (prec_s + rec_s)) if (prec_s + rec_s) > 0 else 0.0
    return tot_s, tp_small, fp_small, fn_small, prec_s, rec_s, f1_s, tp_cases, fn_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá vật thể nhỏ CV-10 cho Faster R-CNN")
    parser.add_argument("--input-root", type=str, default="/kaggle/input")
    parser.add_argument("--working-root", type=str, default="/kaggle/working")
    parser.add_argument("--test-gt", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    args = parser.parse_args()

    input_root = Path(args.input_root)
    working_root = Path(args.working_root)
    search_roots = [working_root, input_root]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_gt_path = Path(args.test_gt) if args.test_gt else Path("/kaggle/input/datasets/tuytnghi/epochn08/epoch/test_gt.json")
    if not test_gt_path.exists():
        test_gt_path = find_file(search_roots, ["test_gt.json"], ("CV10_GT", "cv01", "epoch"))
    assert test_gt_path is not None and test_gt_path.exists(), "Không tìm thấy test_gt.json!"

    ckpt_path = Path(args.ckpt) if args.ckpt else Path("/kaggle/input/datasets/tuytnghi/epochn08/epoch/best_map.pt")
    if not ckpt_path.exists():
        ckpt_path = find_file(search_roots, ["best_map.pt"], ("fold1", "faster_rcnn", "epoch"))
    assert ckpt_path is not None and ckpt_path.exists(), "Không tìm thấy best_map.pt!"
    ckpt_tag = ckpt_path.stem

    src_dirs = [p for p in input_root.rglob("src") if p.is_dir() and (p / "models/faster_rcnn.py").exists()]
    cfg_dirs = [p for p in input_root.rglob("configs") if p.is_dir() and (p / "selected").exists()]
    if src_dirs and str(src_dirs[0].parent) not in sys.path:
        sys.path.insert(0, str(src_dirs[0].parent))

    img_lookup: Dict[str, Path] = {}
    for p in input_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if p.name not in img_lookup or "splits/test" in str(p):
                img_lookup[p.name] = p

    coco_gt = COCO(str(test_gt_path))
    coco_gt.dataset.setdefault("info", {})
    coco_gt.dataset.setdefault("licenses", [])

    gt_info = coco_gt.dataset["info"]
    small_max_area = float(gt_info.get("q1_small_threshold_px2", 14148.75))
    large_min_area = float(gt_info.get("q3_large_threshold_px2", 64665.5))

    test_img_ids = sorted(coco_gt.getImgIds())
    cat_id_to_name = {int(c["id"]): c["name"] for c in coco_gt.dataset["categories"]}
    name_to_cid = {c["name"].strip().lower(): int(c["id"]) for c in coco_gt.dataset["categories"]}
    model_to_gt_cid = {0: name_to_cid.get("drowning", 0), 1: name_to_cid.get("swimming", 1)}

    custom_area_rng = [
        [0.0, 1e10],
        [0.0, float(np.nextafter(small_max_area, 0.0))],
        [small_max_area, large_min_area],
        [float(np.nextafter(large_min_area, 1e10)), 1e10],
    ]

    model, use_adapter, ckpt_epoch = load_faster_rcnn_model(cfg_dirs, ckpt_path, device)
    print(f"[CV-10] Test GT: {test_gt_path} | Checkpoint: {ckpt_path.name} (epoch={ckpt_epoch}) | Small < {small_max_area} px²")

    # Suy luận 203 ảnh Test
    coco_results, preds_by_img = [], {}
    with torch.no_grad():
        for img_id in test_img_ids:
            bname = Path(coco_gt.loadImgs([img_id])[0]["file_name"]).name
            img_rgb = cv2.cvtColor(cv2.imread(str(img_lookup[bname])), cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).to(device)

            if use_adapter and hasattr(model, "predict"):
                out = model.predict([img_tensor])[0]
                boxes = out["boxes"].detach().cpu().numpy()
                labels = out["labels"].detach().cpu().numpy()
                scores = out["scores"].detach().cpu().numpy()
            else:
                out = model([img_tensor])[0]
                fg = out["labels"] > 0
                boxes = out["boxes"][fg].detach().cpu().numpy()
                labels = (out["labels"][fg] - 1).detach().cpu().numpy()
                scores = out["scores"][fg].detach().cpu().numpy()

            img_preds = []
            for (x1, y1, x2, y2), cid, sc in zip(boxes, labels, scores):
                wb, hb = float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))
                if wb <= 0.0 or hb <= 0.0:
                    continue
                gt_cid = model_to_gt_cid.get(int(cid), int(cid))
                coco_results.append({"image_id": int(img_id), "category_id": gt_cid, "bbox": [round(float(x1), 4), round(float(y1), 4), round(wb, 4), round(hb, 4)], "score": round(float(sc), 6)})
                img_preds.append({"xyxy": [float(x1), float(y1), float(x2), float(y2)], "area": wb * hb, "category_id": gt_cid, "score": float(sc)})
            preds_by_img[int(img_id)] = img_preds

    out_dir = working_root / f"cv10_faster_rcnn_{ckpt_tag}_outputs"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "cases_tp").mkdir(parents=True, exist_ok=True)
    (out_dir / "cases_fn").mkdir(parents=True, exist_ok=True)
    (out_dir / f"faster_rcnn_{ckpt_tag}_test_coco_results.json").write_text(json.dumps(coco_results, indent=2), encoding="utf-8")

    # Đánh giá COCO & P/R/F1 Small
    coco_dt = coco_gt.loadRes(coco_results) if coco_results else coco_gt.loadRes([])
    detail_rows, report_rows, tp_cases_all, fn_cases_all = [], [], [], []
    eval_groups = [("All Classes", None)] + [(cname, [cid]) for cid, cname in sorted(cat_id_to_name.items())]

    for grp_name, cids in eval_groups:
        cat_f = cids[0] if cids is not None else None
        ap_all50, ap_s, ap50_s, ap_m, ap_l, ar_s = compute_coco_ap_by_size(coco_gt, coco_dt, custom_area_rng, cat_ids=cids)
        tot_s, tp_s, fp_s, fn_s, p_s, r_s, f1_s, tps, fns = compute_prf_small(coco_gt, test_img_ids, preds_by_img, cat_id_to_name, small_max_area, 0.25, 0.50, cat_f)
        _, _, _, _, _, r_s_050, _, _, _ = compute_prf_small(coco_gt, test_img_ids, preds_by_img, cat_id_to_name, small_max_area, 0.50, 0.50, cat_f)
        if cids is None:
            tp_cases_all, fn_cases_all = tps, fns

        detail_rows.append({
            "model": f"Faster R-CNN ({ckpt_path.name})",
            "checkpoint_epoch": ckpt_epoch,
            "scope": grp_name,
            "q1_small_threshold_px2": small_max_area,
            "num_gt_small": tot_s,
            "ap_all_50": round(ap_all50, 4),
            "ap_small_50_95": round(ap_s, 4),
            "ap50_small": round(ap50_s, 4),
            "ap_medium_50_95": round(ap_m, 4),
            "ap_large_50_95": round(ap_l, 4),
            "ar_small_100": round(ar_s, 4),
            "precision_small_conf025": round(p_s, 4),
            "recall_small_conf025": round(r_s, 4),
            "f1_small_conf025": round(f1_s, 4),
            "tp_small": tp_s,
            "fp_small": fp_s,
            "fn_small": fn_s,
            "recall_small_conf050": round(r_s_050, 4),
        })
        report_rows.append({
            "Nhóm đánh giá": grp_name,
            "Số nhãn GT_small": tot_s,
            "AP all @0.5": round(ap_all50, 4),
            "AP small @0.5:0.95": round(ap_s, 4),
            "AP small @0.5": round(ap50_s, 4),
            "AP medium @0.5:0.95": round(ap_m, 4),
            "AP large @0.5:0.95": round(ap_l, 4),
            "Precision small @0.25": round(p_s, 4),
            "Recall small @0.25": round(r_s, 4),
            "F1 small @0.25": round(f1_s, 4),
        })

    df_report = pd.DataFrame(report_rows)
    pd.DataFrame(detail_rows).to_csv(out_dir / f"cv10_faster_rcnn_{ckpt_tag}_small_eval.csv", index=False, encoding="utf-8-sig")
    df_report.to_csv(out_dir / f"cv10_faster_rcnn_{ckpt_tag}_report_table.csv", index=False, encoding="utf-8-sig")
    if tp_cases_all or fn_cases_all:
        pd.DataFrame(tp_cases_all + fn_cases_all).to_csv(out_dir / f"cv10_faster_rcnn_{ckpt_tag}_small_cases_detail.csv", index=False, encoding="utf-8-sig")

    # Vẽ ảnh minh họa TP & FN vật thể nhỏ (< Q1)
    drowning_cid, swimming_cid = model_to_gt_cid[0], model_to_gt_cid[1]
    gt_small_col, gt_other_col = "#00E676", "#FFD600"
    pred_cols = {drowning_cid: "#FF2A2A", swimming_cid: "#00B4FF"}

    def render_case(ax, img_id: int, prefix: str = "") -> None:
        bname = Path(coco_gt.loadImgs([img_id])[0]["file_name"]).name
        img_rgb = cv2.cvtColor(cv2.imread(str(img_lookup[bname])), cv2.COLOR_BGR2RGB)
        H = img_rgb.shape[0]
        ax.imshow(img_rgb)
        for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])):
            x, y, w, h = a["bbox"]
            is_s = float(a["area"]) < small_max_area
            ec = gt_small_col if is_s else gt_other_col
            ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=2.0 if is_s else 1.2, edgecolor=ec, facecolor="none", linestyle="--"))
            if is_s:
                ax.text(x, max(12, y - 4), f"GT-S:{cat_id_to_name[int(a['category_id'])][:5]} ({int(round(a['area']))}px²)", color="black", fontsize=6.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor=gt_small_col, alpha=0.9, edgecolor="none"))
        for p in preds_by_img.get(img_id, []):
            if p["score"] < 0.25:
                continue
            x1, y1, x2, y2 = p["xyxy"]
            cid = p["category_id"]
            ec = pred_cols.get(cid, "#FF9100")
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor=ec, facecolor="none"))
            ax.text(x1, min(H - 8, y2 + 11), f"{cat_id_to_name[cid]} {p['score']:.2f}", color="white", fontsize=6.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor=ec, alpha=0.9, edgecolor="none"))
        ax.set_title(f"{prefix}{bname.split('_jpg.rf.')[0].split('.jpg')[0][:24]}", fontsize=8.5, fontweight="bold")
        ax.axis("off")

    tp_ids = list(dict.fromkeys(c["image_id"] for c in sorted(tp_cases_all, key=lambda x: (x["category_id"], -x["pred_score"]))))
    fn_ids = list(dict.fromkeys(c["image_id"] for c in sorted(fn_cases_all, key=lambda x: (x["category_id"], x["area"]))))

    for rank, iid in enumerate(tp_ids[:10], 1):
        fig_i, ax_i = plt.subplots(figsize=(5, 5), dpi=300)
        render_case(ax_i, iid, f"TP #{rank:02d} | ")
        fig_i.savefig(out_dir / "cases_tp" / f"tp_small_{rank:02d}_img{iid}.png", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig_i)

    for rank, iid in enumerate(fn_ids[:10], 1):
        fig_i, ax_i = plt.subplots(figsize=(5, 5), dpi=300)
        render_case(ax_i, iid, f"FN #{rank:02d} | ")
        fig_i.savefig(out_dir / "cases_fn" / f"fn_small_{rank:02d}_img{iid}.png", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig_i)

    n_cols = max(min(len(tp_ids), 4), min(len(fn_ids), 4), 1)
    if tp_ids or fn_ids:
        fig_g, axes_g = plt.subplots(2, n_cols, figsize=(4.2 * n_cols, 8.6), dpi=300)
        if n_cols == 1:
            axes_g = np.array(axes_g).reshape(2, 1)
        for c_idx in range(n_cols):
            if c_idx < len(tp_ids):
                render_case(axes_g[0, c_idx], tp_ids[c_idx], "[Phát hiện đúng] ")
            else:
                axes_g[0, c_idx].axis("off")
            if c_idx < len(fn_ids):
                render_case(axes_g[1, c_idx], fn_ids[c_idx], "[Bỏ sót FN] ")
            else:
                axes_g[1, c_idx].axis("off")

        fig_g.legend(
            handles=[
                patches.Patch(edgecolor=gt_small_col, facecolor="none", linestyle="--", linewidth=2, label=f"GT Small (< Q1 = {small_max_area:,.2f} px²)"),
                patches.Patch(edgecolor=gt_other_col, facecolor="none", linestyle="--", linewidth=1.5, label=f"GT Medium/Large (≥ {small_max_area:,.2f} px²)"),
                patches.Patch(edgecolor=pred_cols[drowning_cid], facecolor="none", linewidth=2, label="Pred: Drowning (≥0.25)"),
                patches.Patch(edgecolor=pred_cols[swimming_cid], facecolor="none", linewidth=2, label="Pred: Swimming (≥0.25)"),
            ],
            loc="lower center", ncol=4, frameon=True, fontsize=8.2, bbox_to_anchor=(0.5, 0.01),
        )
        plt.suptitle(f"Đánh giá vật thể nhỏ (Small < Q1 = {small_max_area:,.2f} px²) — Faster R-CNN ({ckpt_path.name})", fontsize=11.5, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0.05, 1, 0.95])
        fig_g.savefig(out_dir / f"cv10_faster_rcnn_{ckpt_tag}_small_grid.png", dpi=300)
        fig_g.savefig(out_dir / f"cv10_faster_rcnn_{ckpt_tag}_small_grid.pdf")
        plt.close(fig_g)

    zip_path = working_root / f"cv10_faster_rcnn_{ckpt_tag}_outputs.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out_dir.parent))

    print("\n=== BẢNG BÁO CÁO CV-10 — FASTER R-CNN ===")
    print(df_report.to_string(index=False))
    print(f"\n[HOÀN TẤT CV-10] Đã nén toàn bộ kết quả tại: {zip_path}")


if __name__ == "__main__":
    main()
