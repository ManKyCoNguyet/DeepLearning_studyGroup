"""T02/T08 - Phân tích lỗi FP/FN trên Development (owner: Tiến). Dùng chung cho cả 4 model.

Ví dụ:
    r = Evaluator().evaluate(model, val_loader, device, return_predictions=True)
    cases = collect_error_cases(r["predictions"], r["ground_truths"], score_threshold=0.25)
    export_error_cases(cases, "reports/tables/error_cases_detr.csv")
    plot_confusion_summary(cases, "reports/figures/error_analysis/detr_confusion.png")
    render_predictions(image, pred, gt, "reports/figures/error_analysis/detr_case.png")

Quy tắc ghép (mỗi ảnh, dự đoán có score >= ngưỡng, xét theo score giảm dần):
    1. TP              : đúng lớp, IoU >= iou_threshold với ground truth chưa được ghép.
    2. FP_class        : đúng vị trí (IoU >= ngưỡng) nhưng SAI LỚP -> nhầm Drowning <-> Swimming.
                         Ground truth đó tính là "bị nhầm lớp", không tính thêm FN.
    3. FP_duplicate    : trúng người đã được box khác ghép (box thừa).
    4. FP_localization : có chồng lên người (0.1 <= IoU < ngưỡng) nhưng lệch box.
    5. FP_background   : không chồng lên người nào (IoU < 0.1) -> báo động giả.
    6. FN              : người thật bị bỏ sót hoàn toàn.
Kích thước đối tượng theo quy ước COCO: small < 32², medium < 96², large >= 96² (pixel, sau resize).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torchvision.ops import box_iou

from src.models.interface import CLASS_NAMES

LOCALIZATION_MIN_IOU = 0.1
ERROR_TYPES = ["TP", "FP_class", "FP_duplicate", "FP_localization", "FP_background", "FN"]


def _iid(x) -> int:
    return int(x.reshape(-1)[0]) if hasattr(x, "reshape") else int(x)


def size_bucket(box) -> str:
    x1, y1, x2, y2 = [float(v) for v in box]
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return "small" if area < 32 ** 2 else ("medium" if area < 96 ** 2 else "large")


def _row(iid, etype, box, gt_class=None, pred_class=None, score=None, iou=None):
    x1, y1, x2, y2 = [round(float(v), 1) for v in box]
    return {"image_id": iid, "error_type": etype, "gt_class": gt_class, "pred_class": pred_class,
            "score": None if score is None else round(float(score), 4),
            "iou": None if iou is None else round(float(iou), 3),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "area": round((x2 - x1) * (y2 - y1), 1), "size": size_bucket(box)}


def collect_error_cases(predictions, ground_truths, score_threshold=0.25, iou_threshold=0.5):
    """Ghép dự đoán với ground truth, trả list dict (một dòng mỗi box, gồm cả TP để tính tỉ lệ)."""
    gt_by_id = {_iid(g["image_id"]): g for g in ground_truths}
    cases = []
    for p in predictions:
        iid = _iid(p["image_id"])
        g = gt_by_id.get(iid)
        gb = g["boxes"].float().reshape(-1, 4) if g is not None else torch.zeros(0, 4)
        gl = g["labels"].tolist() if g is not None else []
        keep = p["scores"] >= score_threshold
        pb, pl, ps = p["boxes"][keep].float().reshape(-1, 4), p["labels"][keep].tolist(), p["scores"][keep]
        order = torch.argsort(ps, descending=True).tolist()
        ious = box_iou(pb, gb) if len(pb) and len(gb) else torch.zeros(len(pb), len(gb))

        matched, confused, tp_pred = {}, {}, set()      # gt j -> pred i
        for i in order:                                  # lượt 1: TP đúng lớp
            cand = [j for j in range(len(gb)) if gl[j] == pl[i] and j not in matched]
            if cand:
                j = max(cand, key=lambda j: float(ious[i, j]))
                if float(ious[i, j]) >= iou_threshold:
                    matched[j] = i
                    tp_pred.add(i)
                    cases.append(_row(iid, "TP", gb[j], CLASS_NAMES[gl[j]], CLASS_NAMES[pl[i]], ps[i], ious[i, j]))
        for i in order:                                  # lượt 2: phân loại các dự đoán sai
            if i in tp_pred:
                continue
            row_iou = ious[i] if len(gb) else torch.zeros(0)
            free = [j for j in range(len(gb)) if j not in matched and j not in confused
                    and float(row_iou[j]) >= iou_threshold]
            if free:
                j = max(free, key=lambda j: float(row_iou[j]))
                confused[j] = i                          # lưu box thật để thống kê theo kích thước người
                cases.append(_row(iid, "FP_class", gb[j], CLASS_NAMES[gl[j]], CLASS_NAMES[pl[i]], ps[i], row_iou[j]))
                continue
            best = float(row_iou.max()) if len(gb) else 0.0
            if best >= iou_threshold:
                etype = "FP_duplicate"
            elif best >= LOCALIZATION_MIN_IOU:
                etype = "FP_localization"
            else:
                etype = "FP_background"
            cases.append(_row(iid, etype, pb[i], None, CLASS_NAMES[pl[i]], ps[i], best))
        for j in range(len(gb)):                         # người thật bị bỏ sót
            if j not in matched and j not in confused:
                cases.append(_row(iid, "FN", gb[j], CLASS_NAMES[gl[j]]))
    return cases


def export_error_cases(cases, output_csv, error_types=None):
    """Ghi CSV; error_types=None ghi tất cả (kể cả TP)."""
    import pandas as pd
    rows = [c for c in cases if error_types is None or c["error_type"] in error_types]
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(_row(0, "TP", [0, 0, 0, 0])))
    df.to_csv(output_csv, index=False)
    return df


def export_false_positives(cases, output_csv):
    return export_error_cases(cases, output_csv, [t for t in ERROR_TYPES if t.startswith("FP")])


def export_false_negatives(cases, output_csv):
    return export_error_cases(cases, output_csv, ["FN"])


def confusion_counts(cases):
    """Ma trận (hàng = thực tế, cột = dự đoán) gồm hàng "Không có người" và cột "Bỏ sót"."""
    import pandas as pd
    names = list(CLASS_NAMES.values())
    rows, cols = names + ["Không có người"], names + ["Bỏ sót"]
    m = pd.DataFrame(0, index=rows, columns=cols)
    for c in cases:
        t = c["error_type"]
        if t in ("TP", "FP_class"):
            m.loc[c["gt_class"], c["pred_class"]] += 1
        elif t == "FN":
            m.loc[c["gt_class"], "Bỏ sót"] += 1
        else:                                            # FP không gắn được với người thật nào
            m.loc["Không có người", c["pred_class"]] += 1
    return m


def plot_confusion_summary(cases, output_path, title="Phân tích lỗi trên Development"):
    """Trái: ma trận nhầm lẫn. Phải: số lỗi theo loại và lớp. Trả (confusion, counts)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    if not cases:
        return None, None
    conf = confusion_counts(cases)
    df = pd.DataFrame(cases)
    df["class"] = df["gt_class"].fillna(df["pred_class"])
    counts = (df[df["error_type"] != "TP"].groupby(["error_type", "class"]).size()
              .unstack(fill_value=0).reindex([t for t in ERROR_TYPES if t != "TP"], fill_value=0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.imshow(conf.values, cmap="Blues")
    ax1.set_xticks(range(len(conf.columns)), conf.columns)
    ax1.set_yticks(range(len(conf.index)), conf.index)
    ax1.set_xlabel("Dự đoán"); ax1.set_ylabel("Thực tế"); ax1.set_title("Ma trận nhầm lẫn (IoU ≥ 0.5)")
    vmax = conf.values.max() or 1
    for r in range(conf.shape[0]):
        for c in range(conf.shape[1]):
            v = int(conf.iat[r, c])
            ax1.text(c, r, v, ha="center", va="center", color="white" if v > vmax / 2 else "black")
    counts.plot(kind="barh", stacked=True, ax=ax2, color=["#d62728", "#2ca02c"][:counts.shape[1]])
    ax2.set_xlabel("Số box"); ax2.set_ylabel(""); ax2.set_title("Loại lỗi theo lớp"); ax2.invert_yaxis()
    fig.suptitle(title)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return conf, counts


def render_predictions(image, prediction, ground_truth, output_path=None, score_threshold=0.25,
                       title=None, highlight=None, ax=None):
    """Vẽ ground truth (nét đứt) và dự đoán (nét liền); đỏ = Drowning, xanh lá = Swimming.

    highlight: (x1, y1, x2, y2) của box cần chú ý -> viền vàng dày.
    """
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    colors = {0: "#ff3030", 1: "#30ff30"}
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image.permute(1, 2, 0).cpu().clamp(0, 1)); ax.axis("off")
    for (x1, y1, x2, y2), l in zip(ground_truth["boxes"].tolist(), ground_truth["labels"].tolist()):
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ls="--", lw=2, color=colors[l]))
    keep = prediction["scores"] >= score_threshold
    for (x1, y1, x2, y2), l, s in zip(prediction["boxes"][keep].tolist(), prediction["labels"][keep].tolist(),
                                      prediction["scores"][keep].tolist()):
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2, color=colors[l]))
        ax.text(x1, y1 - 3, f"{CLASS_NAMES[l]} {s:.2f}", color=colors[l], fontsize=8, backgroundcolor="black")
    if highlight is not None:
        x1, y1, x2, y2 = highlight
        ax.add_patch(patches.Rectangle((x1 - 4, y1 - 4), x2 - x1 + 8, y2 - y1 + 8, fill=False, lw=3, color="yellow"))
    if title:
        ax.set_title(title, fontsize=9)
    if own:
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return ax
