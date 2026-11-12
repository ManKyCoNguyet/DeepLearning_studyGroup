"""Trực quan hóa kernel của lớp Conv2d cuối cùng."""
import argparse, yaml
from pathlib import Path
import torch
from src.models import build_model
from src.evaluation.visualize import visualize_last_conv_filters

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", default="small")
    p.add_argument("--run-name", default="FINAL")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(a.model, 7).to(device)
    checkpoint = torch.load(a.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    out = Path(cfg["logging"]["figure_dir"]); out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.run_name}_last_conv_filters.png"
    visualize_last_conv_filters(model, path)
    print("Saved:", path)

if __name__ == "__main__":
    main()
