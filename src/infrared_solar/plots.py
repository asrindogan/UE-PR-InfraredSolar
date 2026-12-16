"""All figures of the project (saved as 300-dpi PNG).

File names of the research-question figures match the placeholders used in
``Proposal/main.tex`` (``rq1_f1_scores.png`` ...), so replacing the dummy
figures only needs a path change.

Every function takes already-loaded data and an output path, so they can be
used from ``scripts/make_figures.py`` and from the notebook.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless; the notebook switches back to inline
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402

from . import config as C  # noqa: E402
from .metrics import binary_confusion, far_vs_threshold  # noqa: E402
from .results import COLORS, LABELS, Results  # noqa: E402

DPI = 300
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def _save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(np.nanmean(v)), (float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0)


def _seed_note(res: Results, model="cnn"):
    n = len(res.get(model, "standard"))
    return f"mean ± std over {n} seed{'s' if n != 1 else ''}"


# ==========================================================================
# Dataset figures
# ==========================================================================
def plot_class_distribution(df: pd.DataFrame, path):
    """Images per class in the full dataset (log scale shows the imbalance)."""
    counts = df.label_name.value_counts().reindex(C.CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#7f7f7f" if c == C.NORMAL_CLASS else "#c44e52" for c in C.CLASS_NAMES]
    bars = ax.bar(C.CLASS_NAMES, counts.values, color=colors)
    ax.set_yscale("log")
    ax.set_ylabel("Number of images (log scale)")
    ax.set_title(f"InfraredSolarModules class distribution (n = {counts.sum():,})")
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], fontsize=8, padding=2)
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.set_ylim(top=counts.max() * 3)
    return _save(fig, path)


def plot_split_distribution(split_table: pd.DataFrame, path):
    t = split_table.drop(index="Total")[["train", "val", "test"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    t.plot.bar(ax=ax, width=0.8, color=["#4c72b0", "#dd8452", "#55a868"])
    ax.set_yscale("log")
    ax.set_ylabel("Images (log scale)")
    ax.set_title("Stratified train / validation / test split (70 / 15 / 15)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _save(fig, path)


def plot_samples(images, labels, path, per_class=6, seed=0):
    """Grid of example images, one row per class."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(C.NUM_CLASSES, per_class, figsize=(per_class * 0.9, C.NUM_CLASSES * 1.25))
    for ci, name in enumerate(C.CLASS_NAMES):
        idx = np.flatnonzero(labels == ci)
        pick = rng.choice(idx, size=min(per_class, len(idx)), replace=False) if len(idx) else []
        for j in range(per_class):
            ax = axes[ci, j]
            ax.axis("off")
            if j < len(pick):
                ax.imshow(images[pick[j]], cmap="inferno", vmin=0, vmax=255)
        axes[ci, 0].text(-0.15, 0.5, name, transform=axes[ci, 0].transAxes, ha="right",
                         va="center", fontsize=8)
    fig.suptitle("Example infrared images per class (24 × 40 px)", y=1.0)
    return _save(fig, path)


def plot_augmentations(image_uint8, transform, path, n=8, seed=0):
    """The same training image passed through the augmentation pipeline."""
    import torch
    torch.manual_seed(seed)
    x = torch.from_numpy(image_uint8).unsqueeze(0)
    fig, axes = plt.subplots(1, n + 1, figsize=((n + 1) * 0.95, 2.2))
    axes[0].imshow(image_uint8, cmap="inferno")
    axes[0].set_title("original", fontsize=8)
    for k in range(1, n + 1):
        y = transform(x)[0].numpy()
        axes[k].imshow(y, cmap="inferno")
        axes[k].set_title(f"aug {k}", fontsize=8)
    for a in axes:
        a.axis("off")
    return _save(fig, path)


# ==========================================================================
# RQ1 - overall performance
# ==========================================================================
def plot_rq1_f1_scores(res: Results, path):
    cfgs = res.configs()
    means, stds = zip(*[_mean_std([r.metrics["macro_f1"] for r in res.get(*k)]) for k in cfgs])
    fig, ax = plt.subplots(figsize=(1.6 * len(cfgs) + 2, 4))
    bars = ax.bar([LABELS[k].replace(" (", "\n(") for k in cfgs], means, yerr=stds, capsize=5,
                  color=[COLORS[k] for k in cfgs])
    ax.bar_label(bars, labels=[f"{m:.3f}" for m in means], padding=3)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test macro F1")
    ax.set_title(f"Macro F1 ({_seed_note(res)})")
    return _save(fig, path)


def plot_rq1_summary_metrics(res: Results, path):
    metrics = [("accuracy", "Accuracy"), ("macro_precision", "Macro precision"),
               ("macro_recall", "Macro recall"), ("macro_f1", "Macro F1"),
               ("macro_roc_auc", "Macro ROC-AUC")]
    cfgs = res.configs()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(cfgs)
    x = np.arange(len(metrics))
    for i, k in enumerate(cfgs):
        ms = [_mean_std([r.metrics[m] for r in res.get(*k)]) for m, _ in metrics]
        ax.bar(x + (i - (len(cfgs) - 1) / 2) * width, [m for m, _ in ms], width,
               yerr=[s for _, s in ms], capsize=3, label=LABELS[k], color=COLORS[k])
    ax.set_xticks(x, [n for _, n in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"Aggregate test metrics ({_seed_note(res)})")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


def _curves(res: Results, path, keys, ylabel, title, models=("cnn",)):
    """Per-epoch curves; thin lines = individual seeds, thick = seed mean
    (computed over the seeds that are still training at that epoch)."""
    cfgs = [k for k in res.configs() if k[0] in models]
    fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4), squeeze=False)
    for ax, (hkey, sub) in zip(axes[0], keys):
        for k in cfgs:
            hs = [r.history[hkey] for r in res.get(*k)]
            for h in hs:
                ax.plot(range(1, len(h) + 1), h, color=COLORS[k], alpha=0.25, lw=0.8)
            L = max(len(h) for h in hs)
            mean = [np.mean([h[e] for h in hs if len(h) > e]) for e in range(L)]
            ax.plot(range(1, L + 1), mean, color=COLORS[k], lw=2, label=LABELS[k])
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(sub)
        ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def plot_rq1_loss_curves(res: Results, path, models=("cnn",)):
    return _curves(res, path, [("train_loss", "Training loss"), ("val_loss", "Validation loss")],
                   "Cross-entropy loss (as optimised)",
                   "Loss per epoch (thin: individual seeds, thick: mean)", models)


def plot_accuracy_curves(res: Results, path, models=("cnn",)):
    return _curves(res, path, [("train_acc", "Training accuracy"), ("val_acc", "Validation accuracy")],
                   "Accuracy", "Accuracy per epoch (thin: individual seeds, thick: mean)", models)


def plot_rq1_val_f1(res: Results, path, models=("cnn",)):
    return _curves(res, path, [("val_macro_f1", "Validation macro F1 per epoch")], "Macro F1",
                   "", models)


# ==========================================================================
# RQ2 - per-fault recall
# ==========================================================================
def plot_rq2_class_distribution(res: Results, path):
    y = res.runs[0].y_true
    counts = np.bincount(y, minlength=C.NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(C.CLASS_NAMES, counts,
                  color=["#7f7f7f" if c == C.NORMAL_CLASS else "#c44e52" for c in C.CLASS_NAMES])
    ax.bar_label(bars, fontsize=8, padding=2)
    ax.set_yscale("log")
    ax.set_ylim(top=counts.max() * 3)
    ax.set_ylabel("Test images (log scale)")
    ax.set_title(f"Test-set class distribution (n = {counts.sum():,})")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _save(fig, path)


def _per_class_bars(ax, res, metric, model="cnn", classes=None):
    classes = classes or C.CLASS_NAMES
    cfgs = [k for k in res.configs() if k[0] == model]
    width = 0.8 / max(len(cfgs), 1)
    x = np.arange(len(classes))
    for i, k in enumerate(cfgs):
        t = res.per_class_table(*k, metric).loc[classes]
        std = t.std(axis=1, ddof=1).fillna(0) if t.shape[1] > 1 else 0 * t.mean(axis=1)
        ax.bar(x + (i - (len(cfgs) - 1) / 2) * width, t.mean(axis=1), width, yerr=std,
               capsize=2, label=LABELS[k], color=COLORS[k])
    ax.set_xticks(x, classes, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)


def plot_rq2_recall_bars(res: Results, path, model="cnn"):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    _per_class_bars(ax, res, "recall", model)
    ax.set_ylabel("Recall")
    ax.set_title(f"Per-class test recall ({_seed_note(res, model)})")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_rq2_recall_gain_vs_support(res: Results, path, model="cnn"):
    std = res.per_class_table(model, "standard", "recall").mean(axis=1)
    wtd = res.per_class_table(model, "weighted", "recall").mean(axis=1)
    support = np.bincount(res.runs[0].y_true, minlength=C.NUM_CLASSES)
    gain = (wtd - std).values
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(0, color="k", lw=0.8)
    ax.scatter(support, gain, s=50, c=np.where(gain >= 0, "#2ca02c", "#d62728"), zorder=3)
    for s, g, name in zip(support, gain, C.CLASS_NAMES):
        ax.annotate(name, (s, g), textcoords="offset points", xytext=(5, 4), fontsize=8)
    if len(support) > 2:
        rho, p = stats.spearmanr(support, gain)
        ax.set_title(f"Recall gain of class-weighted training vs class size\n"
                     f"(Spearman ρ = {rho:.2f}, p = {p:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("Test images in class (log scale)")
    ax.set_ylabel("Recall(weighted) − Recall(standard)")
    return _save(fig, path)


def plot_rq2_precision_f1(res: Results, path, model="cnn"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, metric in zip(axes, ["precision", "f1"]):
        _per_class_bars(ax, res, metric, model)
        ax.set_title(f"Per-class {'F1' if metric == 'f1' else metric}")
    axes[0].set_ylabel("Score")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Precision / F1 trade-off ({_seed_note(res, model)})")
    return _save(fig, path)


# ==========================================================================
# RQ3 - false alarms on normal modules
# ==========================================================================
def plot_rq3_confusion_matrices(res: Results, path, model="cnn"):
    cfgs = [k for k in res.configs() if k[0] == model]
    fig, axes = plt.subplots(1, len(cfgs), figsize=(5 * len(cfgs), 4.3), squeeze=False)
    for ax, k in zip(axes[0], cfgs):
        runs = res.get(*k)
        cm = sum(binary_confusion(r.y_true, r.y_pred) for r in runs)   # pooled over seeds
        pct = cm / cm.sum(axis=1, keepdims=True)
        annot = np.array([[f"{pct[i, j]:.1%}\n({cm[i, j]:,})" for j in range(2)] for i in range(2)])
        sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                    xticklabels=["Normal", "Faulty"], yticklabels=["Normal", "Faulty"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(LABELS[k])
    fig.suptitle(f"Normal vs faulty confusion matrices (pooled over {len(runs)} seeds; "
                 f"top-right = false alarms)")
    return _save(fig, path)


def plot_rq3_far_miss(res: Results, path):
    cfgs = res.configs()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    metrics = [("false_alarm_rate", "False-alarm rate\n(normal → fault)"),
               ("miss_rate", "Miss rate\n(fault → normal)")]
    width = 0.8 / len(cfgs)
    x = np.arange(len(metrics))
    for i, k in enumerate(cfgs):
        ms = [_mean_std([r.metrics[m] for r in res.get(*k)]) for m, _ in metrics]
        b = ax.bar(x + (i - (len(cfgs) - 1) / 2) * width, [m for m, _ in ms], width,
                   yerr=[s for _, s in ms], capsize=3, label=LABELS[k], color=COLORS[k])
        ax.bar_label(b, labels=[f"{m:.1%}" for m, _ in ms], fontsize=7, padding=2)
    ax.set_xticks(x, [n for _, n in metrics])
    ax.set_ylabel("Rate")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"False-alarm and miss rates ({_seed_note(res)})")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_rq3_far_threshold(res: Results, path, models=("cnn",)):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in [k for k in res.configs() if k[0] in models]:
        curves = [far_vs_threshold(r.y_true, r.probs) for r in res.get(*k)]
        t = curves[0][0]
        far = np.mean([c[1] for c in curves], axis=0)
        miss = np.mean([c[2] for c in curves], axis=0)
        ax.plot(t, far, "-o", ms=3, color=COLORS[k], label=f"{LABELS[k]} – false alarms")
        ax.plot(t, miss, "--", color=COLORS[k], alpha=0.7, label=f"{LABELS[k]} – misses")
    ax.set_xlabel("Decision threshold t  (flag as faulty if 1 − P(No-Anomaly) ≥ t)")
    ax.set_ylabel("Rate (mean over seeds)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("False-alarm and miss rate across decision thresholds")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    return _save(fig, path)


def paired_ttest(res: Results, metric="false_alarm_rate", model="cnn"):
    """Paired t-test (standard vs weighted, paired by seed). Returns dict."""
    a = {r.seed: r.metrics[metric] for r in res.get(model, "standard")}
    b = {r.seed: r.metrics[metric] for r in res.get(model, "weighted")}
    seeds = sorted(set(a) & set(b))
    out = {"metric": metric, "model": model, "seeds": seeds,
           "standard": [a[s] for s in seeds], "weighted": [b[s] for s in seeds]}
    if len(seeds) >= 2:
        d = np.array(out["weighted"]) - np.array(out["standard"])
        t, p = stats.ttest_rel(out["weighted"], out["standard"])
        out.update(mean_diff=float(d.mean()), t=float(t), p=float(p), df=len(seeds) - 1)
    return out


def plot_rq3_far_per_seed(res: Results, path, model="cnn"):
    tt = paired_ttest(res, "false_alarm_rate", model)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for loss in ["standard", "weighted"]:
        ax.plot(tt["seeds"], tt[loss], "-o", color=COLORS[(model, loss)], label=LABELS[(model, loss)])
    ax.set_xticks(tt["seeds"])
    ax.set_xlabel("Random seed")
    ax.set_ylabel("False-alarm rate on normal modules")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    if "t" in tt:
        ax.set_title(f"False-alarm rate per seed — paired t-test: "
                     f"t({tt['df']}) = {tt['t']:.2f}, p = {tt['p']:.4f}")
    else:
        ax.set_title("False-alarm rate per seed (≥2 seeds needed for a t-test)")
    ax.legend(fontsize=8)
    return _save(fig, path)


# ==========================================================================
# Additional evaluation figures
# ==========================================================================
def plot_full_confusion_matrix(res: Results, model, loss, path):
    runs = res.get(model, loss)
    cm = np.sum([np.array(r.metrics["confusion_matrix"]) for r in runs], axis=0)
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    annot = np.array([[f"{pct[i, j]:.2f}" if cm[i, j] else "" for j in range(len(cm))]
                      for i in range(len(cm))])
    sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, ax=ax,
                xticklabels=C.CLASS_NAMES, yticklabels=C.CLASS_NAMES, annot_kws={"size": 7},
                cbar_kws={"label": "Share of true class (row-normalised)"})
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix — {LABELS[(model, loss)]} (pooled over {len(runs)} seeds)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _save(fig, path)


def plot_roc_curves(res: Results, path, model="cnn", seed=None):
    """One-vs-rest ROC curve per class for both losses (one seed)."""
    cfgs = [k for k in res.configs() if k[0] == model]
    fig, axes = plt.subplots(1, len(cfgs), figsize=(7 * len(cfgs), 6), squeeze=False)
    palette = sns.color_palette("tab20", C.NUM_CLASSES)
    for ax, k in zip(axes[0], cfgs):
        runs = res.get(*k)
        r = next((x for x in runs if x.seed == seed), runs[0])
        for ci, name in enumerate(C.CLASS_NAMES):
            yb = (r.y_true == ci).astype(int)
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            fpr, tpr, _ = roc_curve(yb, r.probs[:, ci])
            ax.plot(fpr, tpr, color=palette[ci], lw=1.2, label=f"{name} (AUC {auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("False-positive rate")
        ax.set_ylabel("True-positive rate")
        ax.set_title(f"{LABELS[k]} — seed {r.seed}, macro AUC {r.metrics['macro_roc_auc']:.3f}")
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("One-vs-rest ROC curves on the test set")
    return _save(fig, path)


def plot_model_comparison(res: Results, path):
    """CNN vs transfer-learning model, both losses, main metrics."""
    return plot_rq1_summary_metrics(res, path)


def plot_gradcam_grid(rows, path, title):
    """``rows``: list of dicts {image, class_name, maps: [(label, cam, pred_name, ok)]}."""
    n_cols = 1 + len(rows[0]["maps"])
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(n_cols * 1.7, len(rows) * 1.9))
    axes = np.atleast_2d(axes)
    for i, row in enumerate(rows):
        axes[i, 0].imshow(row["image"], cmap="gray")
        axes[i, 0].set_ylabel(row["class_name"], fontsize=8, rotation=0, ha="right", va="center")
        if i == 0:
            axes[i, 0].set_title("input", fontsize=8)
        for j, (label, cam, pred_name, ok) in enumerate(row["maps"], start=1):
            axes[i, j].imshow(row["image"], cmap="gray")
            axes[i, j].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[i, j].set_xlabel(pred_name, fontsize=7, color="green" if ok else "red")
            if i == 0:
                axes[i, j].set_title(label, fontsize=8)
        for a in axes[i]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle(title + "\n(label under each map = prediction; green correct, red wrong)", fontsize=9)
    return _save(fig, path)


def plot_misclassified(images, y_true, y_pred, probs, path, n=24, seed=0):
    """Gallery of misclassified test images (error analysis)."""
    wrong = np.flatnonzero(y_true != y_pred)
    rng = np.random.default_rng(seed)
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False) if len(wrong) else []
    cols = 8
    rows = max(1, int(np.ceil(len(pick) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.45, rows * 2.4), squeeze=False)
    for a in axes.flat:
        a.axis("off")
    for a, i in zip(axes.flat, pick):
        a.imshow(images[i], cmap="inferno", vmin=0, vmax=255)
        a.set_title(f"T: {C.CLASS_NAMES[y_true[i]]}\nP: {C.CLASS_NAMES[y_pred[i]]}\n"
                    f"({probs[i, y_pred[i]]:.2f})", fontsize=6)
    fig.suptitle(f"Misclassified test images ({len(wrong)} errors in total; T = true, P = predicted)",
                 fontsize=9)
    return _save(fig, path)


def top_confusions(y_true, y_pred, k=15) -> pd.DataFrame:
    """Most frequent (true -> predicted) error pairs."""
    wrong = y_true != y_pred
    pairs = pd.Series(list(zip(y_true[wrong], y_pred[wrong]))).value_counts().head(k)
    support = np.bincount(y_true, minlength=C.NUM_CLASSES)
    return pd.DataFrame([{"true": C.CLASS_NAMES[t], "predicted": C.CLASS_NAMES[p], "count": int(c),
                          "share_of_true_class": c / support[t]}
                         for (t, p), c in pairs.items()])
