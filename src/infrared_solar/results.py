"""Load saved runs and aggregate them over seeds."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

LABELS = {
    ("cnn", "standard"): "CNN (standard)",
    ("cnn", "weighted"): "CNN (class-weighted)",
    ("resnet18", "standard"): "ResNet-18 (standard)",
    ("resnet18", "weighted"): "ResNet-18 (class-weighted)",
}
COLORS = {
    ("cnn", "standard"): "#1f77b4",
    ("cnn", "weighted"): "#ff7f0e",
    ("resnet18", "standard"): "#2ca02c",
    ("resnet18", "weighted"): "#d62728",
}
SCALAR_METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
                  "macro_roc_auc", "false_alarm_rate", "miss_rate"]


@dataclass
class Run:
    name: str
    dir: Path
    model: str
    loss: str
    seed: int
    config: dict
    history: dict
    metrics: dict
    y_true: np.ndarray
    probs: np.ndarray
    test_idx: np.ndarray

    @property
    def key(self):
        return (self.model, self.loss)

    @property
    def y_pred(self):
        return self.probs.argmax(1)


@dataclass
class Results:
    runs: list[Run] = field(default_factory=list)

    def configs(self):
        """(model, loss) pairs present, in a fixed display order."""
        present = {r.key for r in self.runs}
        return [k for k in LABELS if k in present]

    def get(self, model, loss) -> list[Run]:
        return sorted([r for r in self.runs if r.key == (model, loss)], key=lambda r: r.seed)

    def scalar_table(self) -> pd.DataFrame:
        """One row per run with all scalar metrics."""
        rows = [{"model": r.model, "loss": r.loss, "seed": r.seed,
                 "best_epoch": r.history.get("best_epoch"),
                 "train_minutes": r.history.get("train_seconds", np.nan) / 60,
                 **{m: r.metrics[m] for m in SCALAR_METRICS}} for r in self.runs]
        return pd.DataFrame(rows).sort_values(["model", "loss", "seed"]).reset_index(drop=True)

    def summary_table(self) -> pd.DataFrame:
        """Mean and std over seeds for every (model, loss) configuration."""
        t = self.scalar_table()
        g = t.groupby(["model", "loss"])[SCALAR_METRICS]
        out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
        out["n_seeds"] = t.groupby(["model", "loss"]).size()
        cols = ["n_seeds"] + [c for m in SCALAR_METRICS for c in (f"{m}_mean", f"{m}_std")]
        out = out[cols]
        order = [k for k in LABELS if k in out.index]
        return out.loc[order]

    def per_class_table(self, model, loss, metric) -> pd.DataFrame:
        """Rows = classes, columns = seeds, values = per-class ``metric``."""
        runs = self.get(model, loss)
        return pd.DataFrame({r.seed: [r.metrics["per_class"][c][metric] for c in C.CLASS_NAMES]
                             for r in runs}, index=C.CLASS_NAMES)


def load_results(runs_dir: Path = C.RUNS_DIR) -> Results:
    res = Results()
    for d in sorted(Path(runs_dir).glob("*")):
        if not (d / "metrics.json").is_file():
            continue   # unfinished run
        cfg = json.loads((d / "config.json").read_text())
        npz = np.load(d / "predictions.npz")
        res.runs.append(Run(
            name=d.name, dir=d, model=cfg["model"], loss=cfg["loss"], seed=cfg["seed"],
            config=cfg, history=json.loads((d / "history.json").read_text()),
            metrics=json.loads((d / "metrics.json").read_text()),
            y_true=npz["y_true"], probs=npz["probs"], test_idx=npz["test_idx"],
        ))
    return res
