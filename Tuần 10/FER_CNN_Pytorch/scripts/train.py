"""Entrypoint huấn luyện một model; cho phép override tham số từ experiment runner."""
import argparse, csv, yaml
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from src.data.dataset import load_fer2013_dataframe, FER2013Dataset
from src.models import build_model
from src.training.engine import fit
from src.utils.seed import set_seed
from src.utils.wandb_logger import start_wandb, finish_wandb

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--model", default="small")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.learning_rate is not None: cfg["training"]["learning_rate"] = args.learning_rate
    if args.batch_size is not None: cfg["data"]["batch_size"] = args.batch_size
    if args.epochs is not None: cfg["training"]["epochs"] = args.epochs
    if args.seed is not None: cfg["project"]["seed"] = args.seed
    set_seed(cfg["project"]["seed"])
    device = "cuda" if torch.cuda.is_available() and cfg["project"]["device"] == "auto" else (
        "cpu" if cfg["project"]["device"] == "auto" else cfg["project"]["device"])
    df = load_fer2013_dataframe(cfg["data"]["csv_path"])
    train_ds = FER2013Dataset(df, cfg["data"]["train_usage"], augment=True)
    val_ds = FER2013Dataset(df, cfg["data"]["val_usage"], augment=False)
    train_loader = DataLoader(train_ds, batch_size=cfg["data"]["batch_size"], shuffle=True,
                              num_workers=cfg["data"]["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=cfg["data"]["batch_size"], shuffle=False,
                            num_workers=cfg["data"]["num_workers"])
    model = build_model(args.model, cfg["data"]["num_classes"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
        lr=cfg["training"]["learning_rate"], weight_decay=cfg["training"]["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.1)
    run_name = args.run_name or cfg["logging"]["run_name"]
    wandb_cfg = {**cfg["training"], **cfg["data"], **cfg["logging"],
                 "model": args.model, "seed": cfg["project"]["seed"]}
    run = start_wandb(wandb_cfg, run_name)
    log_dir, ckpt_dir = Path(cfg["logging"]["log_dir"]), Path(cfg["logging"]["checkpoint_dir"])
    log_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_name}_training_history.csv"
    ckpt_path = ckpt_dir / f"{run_name}_best.pt"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch","train_loss","train_accuracy","val_loss","val_accuracy","learning_rate"])
        writer.writeheader()
        history, best = fit(model, train_loader, val_loader, criterion, optimizer, device,
            cfg["training"]["epochs"], cfg["training"]["patience"], str(ckpt_path),
            scheduler=scheduler, run=run, csv_writer=writer)
    print("Best:", best, "History:", log_path, "Checkpoint:", ckpt_path)
    finish_wandb(run)

if __name__ == "__main__":
    main()
