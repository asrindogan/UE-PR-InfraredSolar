"""Training and evaluation loops, and the end-to-end ``run_experiment``.

One *run* = one model (cnn | resnet18) x one loss (standard | weighted) x one
random seed. Each run writes to ``results/runs/<model>_<loss>_s<seed>/``:

    config.json        hyper-parameters, class weights, normalisation stats
    history.json       per-epoch train/val loss, accuracy and macro F1
    metrics.json       test-set metrics (see metrics.py)
    report.txt         classification report of the test set
    predictions.npz    test labels + predicted probabilities (for ROC/FAR curves)
    model.pt           best checkpoint (highest validation macro F1)
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import config as C
from .data import DataBundle, compute_class_weights, make_loaders
from .metrics import compute_metrics, report_text
from .models import build_model, count_parameters


# --------------------------------------------------------------------------
# Reproducibility / device
# --------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(preferred: str | None = None) -> torch.device:
    """CUDA (also covers AMD ROCm builds of PyTorch), then Apple MPS, then CPU."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# Loops
# --------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device) -> dict:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return {"loss": total_loss / n, "accuracy": correct / n}


@torch.no_grad()
def predict(model, loader, device, criterion=None):
    """Return ``(labels, probabilities, mean_loss)`` for a whole loader."""
    model.eval()
    all_y, all_p, total_loss, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if criterion is not None:
            total_loss += criterion(logits, y).item() * len(y)
        n += len(y)
        all_y.append(y.cpu())
        all_p.append(torch.softmax(logits, 1).cpu())
    labels = torch.cat(all_y).numpy()
    probs = torch.cat(all_p).numpy()
    return labels, probs, (total_loss / n if criterion is not None else float("nan"))


def fit(model, train_loader, val_loader, criterion, device, epochs, lr, weight_decay,
        patience, log=print):
    """Train with AdamW; keep the weights with the best validation macro F1.

    Early stopping: stop when validation macro F1 has not improved for
    ``patience`` epochs. The learning rate is halved when validation macro F1
    plateaus for 2 epochs.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                           patience=2)
    history: dict = {k: [] for k in ["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                               "val_macro_f1", "lr", "seconds"]}
    best_f1, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        y, p, val_loss = predict(model, val_loader, device, criterion)
        m = compute_metrics(y, p)
        scheduler.step(m["macro_f1"])

        for k, v in [("epoch", epoch), ("train_loss", tr["loss"]), ("train_acc", tr["accuracy"]),
                     ("val_loss", val_loss), ("val_acc", m["accuracy"]),
                     ("val_macro_f1", m["macro_f1"]), ("lr", optimizer.param_groups[0]["lr"]),
                     ("seconds", time.time() - t0)]:
            history[k].append(v)
        log(f"  epoch {epoch:3d} | train loss {tr['loss']:.4f} acc {tr['accuracy']:.3f} | "
            f"val loss {val_loss:.4f} acc {m['accuracy']:.3f} macro-F1 {m['macro_f1']:.3f} | "
            f"{time.time() - t0:.1f}s")

        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = m["macro_f1"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"  early stopping (best epoch {best_epoch}, val macro-F1 {best_f1:.3f})")
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_macro_f1"] = best_f1
    return history


# --------------------------------------------------------------------------
# One complete run
# --------------------------------------------------------------------------
def run_experiment(data: DataBundle, model_name: str, loss: str, seed: int,
                   out_root: Path = C.RUNS_DIR, device=None, epochs=None, batch_size=None,
                   lr=None, num_workers: int = 0, pretrained: bool = True, aug: str = "full",
                   weight_power: float = 1.0, patience=None, log=print) -> dict:
    """Train one model with one loss and one seed, evaluate it on the test
    set and save everything needed for the figures."""
    if loss not in C.LOSSES:
        raise ValueError(f"loss must be one of {C.LOSSES}")
    hp = dict(C.MODEL_DEFAULTS[model_name])
    hp.update({k: v for k, v in dict(epochs=epochs, batch_size=batch_size, lr=lr,
                                     patience=patience).items()
               if v is not None})
    device = get_device(device)
    out_dir = Path(out_root) / C.run_name(model_name, loss, seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(seed)
    train_loader, val_loader, test_loader, stats = make_loaders(
        data, model_name, hp["batch_size"], hp["input_size"], seed, num_workers, aug)

    # Standard training: every sample counts equally.
    # Class-weighted training: the loss of each sample is multiplied by the
    # inverse frequency weight of its class (computed on the training split).
    class_weights = compute_class_weights(data.labels[data.train_idx], power=weight_power)
    weight = class_weights.to(device) if loss == "weighted" else None
    criterion = nn.CrossEntropyLoss(weight=weight)

    model = build_model(model_name, pretrained=pretrained).to(device)
    log(f"[{out_dir.name}] {count_parameters(model):,} parameters on {device}; "
        f"train/val/test = {len(data.train_idx)}/{len(data.val_idx)}/{len(data.test_idx)}")

    run_cfg = {
        "model": model_name, "loss": loss, "seed": seed, "device": str(device),
        "pretrained": pretrained, "aug": aug, "weight_power": weight_power,
        **{k: (list(v) if isinstance(v, tuple) else v) for k, v in hp.items()},
        "class_names": C.CLASS_NAMES,
        "class_weights": class_weights.tolist(),
        "norm_mean": list(stats.mean), "norm_std": list(stats.std),
        "split_seed": C.SPLIT_SEED,
        "n_train": len(data.train_idx), "n_val": len(data.val_idx), "n_test": len(data.test_idx),
        "parameters": count_parameters(model),
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2))

    t0 = time.time()
    history = fit(model, train_loader, val_loader, criterion, device, hp["epochs"], hp["lr"],
                  hp["weight_decay"], hp["patience"], log=log)
    history["train_seconds"] = time.time() - t0

    # Final evaluation on the untouched test split (best checkpoint).
    y_test, p_test, _ = predict(model, test_loader, device)
    metrics = compute_metrics(y_test, p_test)
    log(f"[{out_dir.name}] TEST acc {metrics['accuracy']:.3f} macro-F1 {metrics['macro_f1']:.3f} "
        f"FAR {metrics['false_alarm_rate']:.3f} miss {metrics['miss_rate']:.3f}")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "report.txt").write_text(report_text(y_test, p_test))
    np.savez_compressed(out_dir / "predictions.npz", y_true=y_test, probs=p_test,
                        test_idx=data.test_idx)
    torch.save({"state_dict": model.state_dict(), "config": run_cfg}, out_dir / "model.pt")
    return {"run": out_dir.name, "dir": str(out_dir), **{k: v for k, v in metrics.items()
                                                         if not isinstance(v, (dict, list))}}


def load_checkpoint(path, device="cpu"):
    """Load a saved run checkpoint -> ``(model, config)``."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg
