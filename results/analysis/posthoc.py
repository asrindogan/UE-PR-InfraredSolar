"""Post-hoc improvements on saved predictions (no retraining).

All tuning uses the VALIDATION predictions; the test set is only scored.
  base      - the model as trained (argmax)
  ens5      - average of the 5 seeds' probabilities
  adj       - logit adjustment: p_c * prior_c ** -tau  (tau tuned on val for macro F1).
              tau > 0 favours rare classes, tau < 0 favours frequent ones
              (undoes part of the class weighting).
"""
import glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]   # repository root (results/analysis/ -> ../..)
sys.path.insert(0, str(ROOT / "src"))
from infrared_solar.metrics import compute_metrics

P = Path(__file__).parent / "preds"
cfg = json.load(open(ROOT / "results/runs/cnn_standard_s0/config.json"))
w = np.array(cfg["class_weights"]); prior = (1 / w) / (1 / w).sum()
TAUS = np.round(np.arange(-1.5, 1.51, 0.1), 2)
KEYS = ["accuracy", "macro_f1", "macro_recall", "false_alarm_rate", "miss_rate"]

def score(y, p):
    m = compute_metrics(y, p); return {k: m[k] for k in KEYS}

def adjust(p, tau):
    q = p * prior ** -tau; return q / q.sum(1, keepdims=True)

def best_tau(yv, pv):
    return max(TAUS, key=lambda t: compute_metrics(yv, adjust(pv, t))["macro_f1"])

rows = []
for model in ["cnn", "resnet18"]:
    for loss in ["standard", "weighted"]:
        runs = [np.load(f) for f in sorted(glob.glob(str(P / f"{model}_{loss}_s*.npz")))]
        yv, yt = runs[0]["yv"], runs[0]["yt"]
        per_seed = {"base": [], "adj": []}; taus = []
        for r in runs:
            per_seed["base"].append(score(yt, r["pt"]))
            t = best_tau(yv, r["pv"]); taus.append(float(t))
            per_seed["adj"].append(score(yt, adjust(r["pt"], t)))
        pv = np.mean([r["pv"] for r in runs], 0); pt = np.mean([r["pt"] for r in runs], 0)
        te = best_tau(yv, pv)
        res = {
            "base (mean of seeds)": {k: np.mean([s[k] for s in per_seed["base"]]) for k in KEYS},
            f"adj (mean, taus={taus})": {k: np.mean([s[k] for s in per_seed["adj"]]) for k in KEYS},
            "ens5": score(yt, pt),
            f"ens5+adj (tau={te})": score(yt, adjust(pt, te)),
        }
        for name, m in res.items():
            rows.append({"model": model, "loss": loss, "variant": name, **m})

import pandas as pd
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(df.round(3).to_string(index=False))
df.to_csv(Path(__file__).parent / "posthoc.csv", index=False)
