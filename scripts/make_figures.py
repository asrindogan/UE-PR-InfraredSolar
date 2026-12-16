#!/usr/bin/env python3
"""Create all figures and tables from the saved runs.

    python scripts/make_figures.py                 # results/runs -> results/figures, results/tables
    python scripts/make_figures.py --runs results/smoke --out results/smoke_report

Figures (300-dpi PNG). The rq*.png names match the placeholders in
Proposal/main.tex:

  dataset_class_distribution.png, dataset_split_distribution.png,
  dataset_samples.png, augmentation_examples.png
  rq1_f1_scores.png, rq1_summary_metrics.png, rq1_loss_curves.png,
  rq1_val_f1.png, accuracy_curves.png
  rq2_class_distribution.png, rq2_recall_bars.png,
  rq2_recall_gain_vs_support.png, rq2_precision_f1.png
  rq3_confusion_matrices.png, rq3_far_miss.png, rq3_far_threshold.png,
  rq3_far_per_seed.png
  confusion_matrix_<model>_<loss>.png, roc_curves_<model>.png,
  model_comparison.png, gradcam.png, misclassified_<model>_<loss>.png
  (+ the curve figures for the transfer model: *_resnet18.png)

Tables (CSV): model_comparison.csv, all_runs.csv,
  classification_report_<model>_<loss>.csv, top_confusions_<model>_<loss>.csv,
  ttests.csv, class_distribution.csv, split_distribution.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from infrared_solar import config as C  # noqa: E402
from infrared_solar import plots as P  # noqa: E402
from infrared_solar.data import NormStats, build_transform, class_distribution, load_data  # noqa: E402
from infrared_solar.engine import load_checkpoint  # noqa: E402
from infrared_solar.gradcam import GradCAM  # noqa: E402
from infrared_solar.models import gradcam_layer  # noqa: E402
from infrared_solar.results import LABELS, load_results  # noqa: E402


def gradcam_figure(res, data, path, seed=0):
    """One correctly-labelled test image per class, Grad-CAM of every config."""
    cfgs = res.configs()
    models = {}
    for k in cfgs:
        runs = res.get(*k)
        r = next((x for x in runs if x.seed == seed), runs[0])
        model, cfg = load_checkpoint(r.dir / "model.pt")
        tf = build_transform(cfg["model"], False, NormStats(tuple(cfg["norm_mean"]), tuple(cfg["norm_std"])),
                             tuple(cfg["input_size"]))
        models[k] = (model, tf, GradCAM(model, gradcam_layer(model, cfg["model"])))

    rng = np.random.default_rng(seed)
    rows = []
    for ci, name in enumerate(C.CLASS_NAMES):
        cand = data.test_idx[data.labels[data.test_idx] == ci]
        if not len(cand):
            continue
        i = rng.choice(cand)
        img = data.images[i]
        maps = []
        for k in cfgs:
            model, tf, cam = models[k]
            x = tf(torch.from_numpy(img).unsqueeze(0))
            heat, pred, _ = cam(x)
            # resize CAM back to the native 40x24 image for overlay
            heat = torch.nn.functional.interpolate(torch.from_numpy(heat)[None, None], size=img.shape,
                                                   mode="bilinear", align_corners=False)[0, 0].numpy()
            maps.append((LABELS[k].replace(" (", "\n("), heat, C.CLASS_NAMES[pred], pred == ci))
        rows.append({"image": img, "class_name": name, "maps": maps})
    for _, _, cam in models.values():
        cam.remove()
    return P.plot_gradcam_grid(rows, path, "Grad-CAM: image regions driving each model's prediction")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(C.RUNS_DIR))
    ap.add_argument("--out", default=str(C.RESULTS_DIR), help="writes <out>/figures and <out>/tables")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--limit-per-class", type=int, default=None,
                    help="must match the value used for training (smoke tests only)")
    ap.add_argument("--primary", default="cnn", help="model used for the RQ figures")
    args = ap.parse_args()

    fig_dir, tab_dir = Path(args.out) / "figures", Path(args.out) / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # ---------------- dataset ----------------
    data = load_data(args.data_dir, limit_per_class=args.limit_per_class)
    class_distribution(data.df).to_csv(tab_dir / "class_distribution.csv")
    data.split_table().to_csv(tab_dir / "split_distribution.csv")
    saved += [
        P.plot_class_distribution(data.df, fig_dir / "dataset_class_distribution.png"),
        P.plot_split_distribution(data.split_table(), fig_dir / "dataset_split_distribution.png"),
        P.plot_samples(data.images, data.labels, fig_dir / "dataset_samples.png"),
        P.plot_augmentations(data.images[data.train_idx[0]],
                             build_transform("cnn", True, NormStats((0.0,), (1.0,)),
                                             (C.IMAGE_HEIGHT, C.IMAGE_WIDTH)),
                             fig_dir / "augmentation_examples.png"),
    ]

    res = load_results(args.runs)
    if not res.runs:
        print(f"No finished runs in {args.runs}; only dataset figures were created.")
        return
    m = args.primary
    has_pair = all(res.get(m, loss) for loss in C.LOSSES)

    # ---------------- tables ----------------
    res.scalar_table().to_csv(tab_dir / "all_runs.csv", index=False)
    summary = res.summary_table()
    summary.to_csv(tab_dir / "model_comparison.csv")
    for k in res.configs():
        rows = {}
        for metric in ["precision", "recall", "f1"]:
            t = res.per_class_table(*k, metric)
            rows[f"{metric}_mean"] = t.mean(axis=1)
            rows[f"{metric}_std"] = t.std(axis=1, ddof=1) if t.shape[1] > 1 else 0.0
        rows["support"] = np.bincount(res.runs[0].y_true, minlength=C.NUM_CLASSES)
        pd.DataFrame(rows, index=C.CLASS_NAMES).round(4).to_csv(
            tab_dir / f"classification_report_{k[0]}_{k[1]}.csv")
        y = np.concatenate([r.y_true for r in res.get(*k)])
        p = np.concatenate([r.y_pred for r in res.get(*k)])
        P.top_confusions(y, p).to_csv(tab_dir / f"top_confusions_{k[0]}_{k[1]}.csv", index=False)

    # ---------------- RQ1 ----------------
    saved += [P.plot_rq1_f1_scores(res, fig_dir / "rq1_f1_scores.png"),
              P.plot_rq1_summary_metrics(res, fig_dir / "rq1_summary_metrics.png"),
              P.plot_model_comparison(res, fig_dir / "model_comparison.png")]
    for model in sorted({k[0] for k in res.configs()}):
        suffix = "" if model == m else f"_{model}"
        saved += [P.plot_rq1_loss_curves(res, fig_dir / f"rq1_loss_curves{suffix}.png", (model,)),
                  P.plot_rq1_val_f1(res, fig_dir / f"rq1_val_f1{suffix}.png", (model,)),
                  P.plot_accuracy_curves(res, fig_dir / f"accuracy_curves{suffix}.png", (model,)),
                  P.plot_roc_curves(res, fig_dir / f"roc_curves_{model}.png", model)]

    # ---------------- RQ2 / RQ3 ----------------
    saved.append(P.plot_rq2_class_distribution(res, fig_dir / "rq2_class_distribution.png"))
    saved.append(P.plot_rq3_far_miss(res, fig_dir / "rq3_far_miss.png"))
    if has_pair:
        saved += [P.plot_rq2_recall_bars(res, fig_dir / "rq2_recall_bars.png", m),
                  P.plot_rq2_recall_gain_vs_support(res, fig_dir / "rq2_recall_gain_vs_support.png", m),
                  P.plot_rq2_precision_f1(res, fig_dir / "rq2_precision_f1.png", m),
                  P.plot_rq3_confusion_matrices(res, fig_dir / "rq3_confusion_matrices.png", m),
                  P.plot_rq3_far_threshold(res, fig_dir / "rq3_far_threshold.png", (m,)),
                  P.plot_rq3_far_per_seed(res, fig_dir / "rq3_far_per_seed.png", m)]
        tests = [P.paired_ttest(res, metric, model)
                 for model in sorted({k[0] for k in res.configs()})
                 if all(res.get(model, loss) for loss in C.LOSSES)
                 for metric in ["macro_f1", "macro_recall", "false_alarm_rate", "miss_rate"]]
        pd.DataFrame(tests).to_csv(tab_dir / "ttests.csv", index=False)
    else:
        print(f"Need both losses for model {m!r} for the RQ2/RQ3 comparison figures.")

    # ---------------- per-config extras ----------------
    for k in res.configs():
        saved.append(P.plot_full_confusion_matrix(res, *k, fig_dir / f"confusion_matrix_{k[0]}_{k[1]}.png"))
        r = res.get(*k)[0]
        if len(r.test_idx) and r.test_idx.max() < len(data.images):
            saved.append(P.plot_misclassified(data.images[r.test_idx], r.y_true, r.y_pred, r.probs,
                                              fig_dir / f"misclassified_{k[0]}_{k[1]}.png"))
    if all((r.dir / "model.pt").exists() for r in res.runs):
        saved.append(gradcam_figure(res, data, fig_dir / "gradcam.png"))

    print("\nModel comparison (mean over seeds):")
    cols = ["n_seeds", "accuracy_mean", "macro_f1_mean", "macro_recall_mean", "macro_roc_auc_mean",
            "false_alarm_rate_mean", "miss_rate_mean"]
    print(summary[cols].round(4).to_string())
    print(f"\nSaved {len(saved)} figures to {fig_dir} and tables to {tab_dir}")


if __name__ == "__main__":
    main()
