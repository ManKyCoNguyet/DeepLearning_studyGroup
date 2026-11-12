"""Training/evaluation loop dùng chung cho mọi kiến trúc CNN."""
import torch
from tqdm import tqdm

def run_epoch(model, loader, criterion, device, optimizer=None):
    """Chạy một epoch; optimizer=None tương ứng evaluation."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}

def fit(model, train_loader, val_loader, criterion, optimizer, device,
        epochs, patience, checkpoint_path, scheduler=None, run=None, csv_writer=None):
    """Huấn luyện, early stopping theo val_loss và lưu checkpoint tốt nhất."""
    best_loss, best_epoch, stale = float("inf"), 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        train_m = run_epoch(model, train_loader, criterion, device, optimizer)
        val_m = run_epoch(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step(val_m["loss"])
        lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch, "train_loss": train_m["loss"],
            "train_accuracy": train_m["accuracy"],
            "val_loss": val_m["loss"], "val_accuracy": val_m["accuracy"],
            "learning_rate": lr
        }
        history.append(row)
        if run is not None:
            import wandb
            wandb.log(row, step=epoch)
        if csv_writer is not None:
            csv_writer.writerow(row)
        if val_m["loss"] < best_loss:
            best_loss, best_epoch, stale = val_m["loss"], epoch, 0
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "best_val_loss": best_loss
            }, checkpoint_path)
        else:
            stale += 1
        print(f"Epoch {epoch}/{epochs} train={train_m} val={val_m}")
        if stale >= patience:
            print(f"Early stopping tại epoch {epoch}")
            break
    return history, {"best_epoch": best_epoch, "best_val_loss": best_loss}
