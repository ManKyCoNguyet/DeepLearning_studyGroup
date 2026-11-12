"""Đánh giá checkpoint tốt nhất trên PrivateTest."""
import argparse, yaml
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from src.data.dataset import load_fer2013_dataframe, FER2013Dataset, LABEL_NAMES
from src.models import build_model
from src.evaluation.evaluate import evaluate_model
from src.evaluation.visualize import save_confusion_matrix, save_prediction_examples

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", default="small")
    p.add_argument("--run-name", default="FINAL")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_fer2013_dataframe(cfg["data"]["csv_path"])
    ds = FER2013Dataset(df, cfg["data"]["test_usage"], augment=False)
    loader = DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=False)
    model = build_model(a.model, 7).to(device)
    ckpt = torch.load(a.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    metrics, yt, yp, cm, report = evaluate_model(model, loader, device, LABEL_NAMES)
    out = Path(cfg["logging"]["figure_dir"]); out.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(cm, LABEL_NAMES, out / f"{a.run_name}_confusion_matrix.png")
    save_prediction_examples(ds, yt, yp, out / f"{a.run_name}_prediction_examples.png")
    print("TEST METRICS:", metrics)
    print("CLASSIFICATION REPORT:", report)

if __name__ == "__main__":
    main()
