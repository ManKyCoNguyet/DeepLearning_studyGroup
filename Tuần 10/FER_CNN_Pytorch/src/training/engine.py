"""Training/evaluation loop dùng chung cho mọi kiến trúc CNN."""
import torch
from tqdm import tqdm

def run_epoch(model, loader, criterion, device, optimizer=None):
    """optimizer=None -> evaluation."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with (torch.enable_grad() if training else torch.no_grad()):
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward(); optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}

def fit(model, train_loader, val_loader, cfg, run_dir, logger=None):
    """CrossEntropyLoss + Adam + ReduceLROnPlateau; early stopping theo val_loss; lưu best.pt + last.pt + history.csv."""
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=cfg.get("sched_patience", 3))

    best_loss, best_epoch, stale, history = float("inf"), 0, 0, []
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va["loss"])
        row = {"epoch": epoch,
               "train_loss": tr["loss"], "train_accuracy": tr["accuracy"],
               "val_loss": va["loss"], "val_accuracy": va["accuracy"],
               "lr": optimizer.param_groups[0]["lr"], "elapsed_sec": time.time() - t0}
        history.append(row)
        if logger: logger.log_epoch(row)
        print(f"Epoch {epoch:02d} | train {tr['loss']:.4f}/{tr['accuracy']:.4f} | "
              f"val {va['loss']:.4f}/{va['accuracy']:.4f} | lr {row['lr']:.2e}")

        payload = {"epoch": epoch, "model_state_dict": model.state_dict(),
                   "optimizer_state_dict": optimizer.state_dict(),
                   "val_loss": va["loss"], "config": cfg}
        torch.save(payload, run_dir / "last.pt")                 # checkpoint cuối
        if va["loss"] < best_loss:
            best_loss, best_epoch, stale = va["loss"], epoch, 0
            torch.save(payload, run_dir / "best.pt")             # checkpoint tốt nhất
        else:
            stale += 1
            if stale >= cfg["patience"]:
                print(f"Early stopping tại epoch {epoch} (best epoch {best_epoch})")
                break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    return history, {"best_epoch": best_epoch, "best_val_loss": best_loss,
                     "epochs_run": len(history), "runtime_sec": time.time() - t0}

@torch.no_grad()
def predict_all(model, loader):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()

def classification_metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f1)}
