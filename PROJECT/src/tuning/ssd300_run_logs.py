"""Bổ sung log cho các run SSD300 theo quy định trong file phân công (owner: Danh).

Script chỉ THÊM file, không sửa/xoá file gốc (summary.json, best.pt, training_history.csv).
Với mỗi run trong experiments/ssd300/<loại>/<experiment_id>/ sẽ tạo:
    - metrics_summary.json : đúng các cột "Summary columns" (sheet 12. DANH MỤC)
    - run_info.md          : mô tả run (mục đích, lệnh chạy, cấu hình, kết quả, lý do dừng, GPU, W&B)
Và tạo 1 file sổ thí nghiệm gom tất cả run:
    - experiments/ssd300/ssd300_experiment_log.csv  (dán vào Google Sheet nhật ký thí nghiệm)

Chạy từ thư mục PROJECT:
    python -m src.tuning.ssd300_run_logs
Chạy lại bao nhiêu lần cũng được (file sinh ra bị ghi đè bằng nội dung mới, file gốc không đụng tới).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

EXP_DIR = Path("experiments/ssd300")
LOG_CSV = EXP_DIR / "ssd300_experiment_log.csv"
TRIALS_CSV = Path("reports/tables/hyperparameter_study/ssd300_optuna_trials.csv")
BEST_CONFIG = Path("configs/selected/ssd300_best.yaml")
# Link W&B sau khi chạy `wandb sync` (run offline không tự có URL). Thêm 1 dòng mỗi khi sync run mới.
WANDB_URLS_CSV = EXP_DIR / "wandb_urls.csv"

TV = "TV2"          # số thứ tự thành viên của Danh trong tên run W&B: TV{n}_{Model}_{Experiment}_{Fold}_{Seed}
MODEL_NAME = "SSD300"
NA = "NA"

# Lệnh đã chạy trên Colab (lấy từ experiments/ssd300/colab_d02.ipynb)
COMMANDS = {
    "baseline": "python -m src.tuning.ssd300_tuning baseline --num-workers 2 --wandb offline",
    "optuna": "python -m src.tuning.ssd300_tuning optuna --num-workers 2 --wandb offline",
    "confirm": "python -m src.tuning.ssd300_tuning confirm --num-workers 2 --wandb offline",
    "rq1": "python -m src.tuning.ssd300_rq1 --num-workers 2 --wandb offline",
}

# Đúng thứ tự cột "Summary columns" trong sheet 12. DANH MỤC
SUMMARY_COLUMNS = [
    "experiment_id", "model", "experiment_type", "fold", "seed", "best_epoch",
    "best_val_map_50", "best_val_map_50_95", "precision", "recall",
    "latency_ms_per_image", "fps", "num_parameters", "train_time_sec",
    "checkpoint_path", "wandb_run_url", "status", "notes",
]
# Sổ thí nghiệm = summary + vài cột để đọc nhanh
LOG_COLUMNS = SUMMARY_COLUMNS[:3] + ["stage", "run_name", "optuna_trial"] + SUMMARY_COLUMNS[3:] + [
    "optimizer", "learning_rate", "weight_decay", "batch_size", "max_epochs",
    "max_train_batches", "epochs_run", "start_time", "end_time", "device", "torch", "pretrained",
]


def read_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_history(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def count_parameters():
    """Đếm số tham số SSD300 (2 lớp + nền). Không cần tải weights vì số tham số như nhau."""
    try:
        from src.models.ssd300 import build_ssd300
        model = build_ssd300(pretrained=None)
        return sum(p.numel() for p in model.parameters())
    except Exception as exc:  # thiếu torch thì ghi NA, không tự bịa số
        print("Không đếm được số tham số:", exc)
        return NA


def load_trials():
    """experiment_id -> dòng của trial trong ssd300_optuna_trials.csv."""
    trials = {}
    if TRIALS_CSV.exists():
        with open(TRIALS_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                trials[row["user_attrs_experiment_id"]] = row
    return trials


def find_runs():
    """Trả list (stage, run_dir). stage = baseline / optuna / confirm / rq1."""
    places = [
        ("baseline", EXP_DIR / "baseline"),
        ("optuna", EXP_DIR / "optuna"),
        ("confirm", EXP_DIR / "hyperparameter_study" / "confirm"),
        ("rq1", EXP_DIR / "rq1"),
    ]
    runs = []
    for stage, folder in places:
        if not folder.exists():
            continue
        for run_dir in sorted(folder.iterdir()):
            if (run_dir / "summary.json").exists():
                runs.append((stage, run_dir))
    return runs


def make_run_name(stage, fold, seed, trial):
    """Tên run theo quy ước file phân công, ví dụ TV2_SSD300_RQ1_Fold1_Seed42."""
    if stage == "baseline":
        exp = "Baseline"
    elif stage == "optuna":
        exp = f"Optuna-T{int(trial):02d}"
    elif stage == "confirm":
        exp = "HPO-Confirm"
    else:
        exp = "RQ1"
    return f"{TV}_{MODEL_NAME}_{exp}_Fold{fold}_Seed{seed}"


def make_notes(stage, summary, history, trial_row, best_trial):
    status = summary["status"]
    if stage == "baseline":
        return ("Fast smoke baseline (pretrained COCO, tối đa 3 epochs x 30 batches) để kiểm tra pipeline; "
                "không dùng để xếp hạng mô hình.")
    if stage == "optuna":
        trial = trial_row["number"] if trial_row else "?"
        text = f"Optuna trial #{trial} (TPE + MedianPruner, chỉ fold 1)."
        if status == "pruned":
            text += (f" Bị MedianPruner dừng sau epoch {len(history)}; giá trị lúc prune = "
                     f"{float(trial_row['value']):.4f}." if trial_row else " Bị MedianPruner dừng.")
        if str(trial) == str(best_trial):
            text += " Đây là trial tốt nhất, được chọn để xác nhận 3-fold."
        return text
    if stage == "confirm":
        return (f"Xác nhận 3-fold Development cho trial #{best_trial} (cấu hình trong configs/selected/ssd300_best.yaml). "
                "Fold 1 cũng là fold dùng để chọn trial nên mean CV hơi lạc quan.")
    return "RQ1 3-fold Development."


def write_run_info(run_dir, stage, info, summary, config, history, notes):
    params = summary.get("params", {})
    last = history[-1] if history else {}
    wandb_dirs = sorted(p.name for p in (run_dir / "wandb").glob("offline-run-*")) if (run_dir / "wandb").exists() else []
    files = sorted(p.name for p in run_dir.iterdir())

    lines = [
        f"# {info['experiment_id']}",
        "",
        "| Mục | Giá trị |",
        "|---|---|",
        f"| Experiment ID | `{info['experiment_id']}` |",
        f"| Tên run (quy ước nhóm) | `{info['run_name']}` |",
        f"| Người chạy | Danh |",
        f"| Model | {MODEL_NAME} |",
        f"| Giai đoạn | {stage} (experiment_type = {info['experiment_type']}) |",
        f"| Optuna trial | {info['optuna_trial']} |",
        f"| Fold / Seed | {info['fold']} / {info['seed']} |",
        f"| Bắt đầu – kết thúc | {info['start_time']} → {info['end_time']} |",
        f"| Thiết bị | {summary.get('device', NA)} (Google Colab), torch {summary.get('torch', NA)} |",
        f"| Pretrained | {summary.get('pretrained', NA)} |",
        f"| Trạng thái | {summary['status']} |",
        "",
        "## Mục đích",
        notes,
        "",
        "## Lệnh chạy",
        "```bash",
        COMMANDS.get(stage, NA),
        "```",
        "Chạy trên Colab từ thư mục PROJECT; dữ liệu đọc theo `data/splits/video_group_manifest.csv`, "
        "chỉ dùng split train/val của Development, **không dùng Test**.",
        "",
        "## Cấu hình",
        f"- optimizer: {params.get('optimizer', NA)}",
        f"- learning_rate: {params.get('learning_rate', NA)}",
        f"- weight_decay: {params.get('weight_decay', NA)}",
        f"- batch_size: {params.get('batch_size', NA)}",
        f"- max_epochs: {config.get('max_epochs', NA)}, patience: {config.get('patience', NA)}, "
        f"monitor: {config.get('monitor', NA)}",
        f"- max_train_batches: {config.get('max_train_batches') or 'không giới hạn (cả tập train của fold)'}",
        f"- image_size: {config.get('image_size', NA)}",
        "",
        "## Kết quả (epoch tốt nhất theo monitor)",
        f"- best_epoch: {info['best_epoch']} / số epoch đã chạy: {info['epochs_run']}",
        f"- val mAP@0.5: {info['best_val_map_50']}",
        f"- val mAP@0.5:0.95: {info['best_val_map_50_95']}",
        f"- precision / recall: {info['precision']} / {info['recall']}",
        f"- tổng thời gian train: {info['train_time_sec']} s",
        f"- epoch cuối: train_loss {last.get('train_loss', NA)}, val_loss {last.get('val_loss', NA)}",
        ("- latency/FPS: chưa đo ở giai đoạn này (đo chung ở bước tổng hợp RQ1 trên cùng thiết bị)."
         if info["latency_ms_per_image"] == NA else
         f"- latency: {info['latency_ms_per_image']} ms/ảnh, FPS: {info['fps']} "
         "(batch 1, warmup 20, đo 100 lần trên best.pt bằng profile_model của metrics.py, xem eval_best.json)"),
        "",
        "## Lý do dừng",
    ]
    if summary["status"] == "pruned":
        lines.append(f"MedianPruner của Optuna dừng trial sau epoch {info['epochs_run']} vì kém median các trial trước.")
    elif summary["status"] == "early_stopped":
        lines.append(f"Early stopping: {config.get('monitor')} không tăng sau {config.get('patience')} epoch.")
    else:
        lines.append("Chạy hết số epoch tối đa.")
    lines += [
        "",
        "## GPU",
        ("Tesla T4 15 GB (Colab). Cột `gpu_mem_mb` trong training_history.csv là `torch.cuda.max_memory_allocated()` "
         "không reset giữa các trial (các trial Optuna chạy chung 1 process) nên là đỉnh cộng dồn, "
         "không phải bộ nhớ riêng của run này. Không có trial nào bị OOM/FAIL."
         if stage != "rq1" else
         f"{summary.get('device', NA)}. Cột `gpu_mem_mb` là `torch.cuda.max_memory_allocated()`, 3 fold chạy chung "
         "1 process nên là đỉnh cộng dồn từ fold đầu đến fold này."),
        "",
        "## W&B",
        (f"- URL: {info['wandb_run_url']} (chạy chế độ offline, chưa sync)" if info["wandb_run_url"] == NA
         else f"- URL: {info['wandb_run_url']} (chạy offline trên Colab, đã sync bằng lệnh bên dưới)"),
        f"- Thư mục offline: {', '.join(wandb_dirs) if wandb_dirs else NA}",
        "- Sync: `wandb sync --include-synced --entity tiennguyen0712-saigon-univercity --project pool-drowning-detection "
        + (f"{run_dir.as_posix()}/wandb/{wandb_dirs[0]}" if wandb_dirs else "<thư mục>") + "`",
        "",
        "## File trong thư mục",
        "- " + ", ".join(files),
        "- `best.pt`: checkpoint tốt nhất; `summary.json`: summary gốc do ssd300_tuning ghi; "
        "`metrics_summary.json`: summary theo cột chuẩn của nhóm (sinh bởi src/tuning/ssd300_run_logs.py).",
        "",
    ]
    (run_dir / "run_info.md").write_text("\n".join(lines), encoding="utf-8")


def load_wandb_urls():
    """Đọc experiments/ssd300/wandb_urls.csv -> {experiment_id: url}. Không có file thì trả dict rỗng."""
    urls = {}
    if WANDB_URLS_CSV.exists():
        with open(WANDB_URLS_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                urls[row["experiment_id"].strip()] = row["wandb_url"].strip()
    return urls


def main():
    trials = load_trials()
    wandb_urls = load_wandb_urls()
    best_trial = NA
    if BEST_CONFIG.exists():
        best_trial = read_yaml(BEST_CONFIG).get("evidence", {}).get("best_trial", NA)
    num_params = count_parameters()

    log_rows = []
    for stage, run_dir in find_runs():
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        config = read_yaml(run_dir / "config.yaml")
        history = read_history(run_dir / "training_history.csv")
        best = summary.get("best_row", {})
        params = summary.get("params", {})
        trial_row = trials.get(summary["experiment_id"])
        trial = config.get("trial")
        fold = config.get("fold", summary.get("fold"))
        seed = config.get("seed", 42)
        notes = make_notes(stage, summary, history, trial_row, best_trial)

        info = {
            "experiment_id": summary["experiment_id"],
            "model": MODEL_NAME,
            "experiment_type": history[0]["experiment_type"] if history else NA,
            "stage": stage,
            "run_name": make_run_name(stage, fold, seed, trial),
            "optuna_trial": trial if trial is not None else NA,
            "fold": fold,
            "seed": seed,
            "best_epoch": summary.get("best_epoch", NA),
            "best_val_map_50": best.get("val_map50", NA),
            "best_val_map_50_95": best.get("val_map50_95", NA),
            "precision": best.get("val_precision", NA),
            "recall": best.get("val_recall", NA),
            "latency_ms_per_image": NA,
            "fps": NA,
            "num_parameters": num_params,
            "train_time_sec": summary.get("train_time_s", NA),
            "checkpoint_path": (run_dir / "best.pt").as_posix() if (run_dir / "best.pt").exists() else NA,
            "wandb_run_url": wandb_urls.get(summary["experiment_id"], summary.get("wandb_url", NA)),
            "status": summary["status"],
            "notes": notes,
            "optimizer": params.get("optimizer", NA),
            "learning_rate": params.get("learning_rate", NA),
            "weight_decay": params.get("weight_decay", NA),
            "batch_size": params.get("batch_size", NA),
            "max_epochs": config.get("max_epochs", NA),
            "max_train_batches": config.get("max_train_batches") if config.get("max_train_batches") is not None else NA,
            "epochs_run": len(history),
            "start_time": history[0]["timestamp"] if history else NA,
            "end_time": history[-1]["timestamp"] if history else NA,
            "device": summary.get("device", NA),
            "torch": summary.get("torch", NA),
            "pretrained": summary.get("pretrained", NA),
        }

        # Run RQ1 có eval_best.json (best.pt được đánh giá lại + đo latency) -> lấy số từ file này
        eval_file = run_dir / "eval_best.json"
        if eval_file.exists():
            ev = json.loads(eval_file.read_text(encoding="utf-8"))
            # key theo evaluator.py / metrics.py bản mới của Tiến
            info["best_val_map_50"] = ev.get("map_50", NA)
            info["best_val_map_50_95"] = ev.get("map_50_95", NA)
            info["precision"] = ev.get("precision", NA)
            info["recall"] = ev.get("recall", NA)
            info["latency_ms_per_image"] = ev.get("latency_ms_per_image", NA)
            info["fps"] = ev.get("fps", NA)
            info["num_parameters"] = ev.get("num_params", num_params)

        metrics_summary = {k: info[k] for k in SUMMARY_COLUMNS}
        (run_dir / "metrics_summary.json").write_text(
            json.dumps(metrics_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        write_run_info(run_dir, stage, info, summary, config, history, notes)
        log_rows.append(info)
        print("OK", stage, info["experiment_id"], info["status"])

    with open(LOG_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Đã ghi {len(log_rows)} run vào {LOG_CSV}")


if __name__ == "__main__":
    main()
