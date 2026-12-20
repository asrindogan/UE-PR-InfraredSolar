"""Recompute val + test probabilities for every saved run (for post-hoc analysis)."""
import sys, glob
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]   # repository root (results/analysis/ -> ../..)
sys.path.insert(0, str(ROOT / "src"))
from infrared_solar.data import load_data, make_loaders
from infrared_solar.engine import load_checkpoint, predict, get_device

dev = get_device()
out = Path(__file__).parent / "preds"; out.mkdir(exist_ok=True)
data = load_data()
for ck in sorted(glob.glob(str(ROOT / "results/runs/*_s*/model.pt"))):
    name = Path(ck).parent.name
    if (out / f"{name}.npz").exists():
        continue
    model, cfg = load_checkpoint(ck, dev)
    _, val_l, test_l, _ = make_loaders(data, cfg["model"], 256, tuple(cfg["input_size"]), 0)
    yv, pv, _ = predict(model, val_l, dev)
    yt, pt, _ = predict(model, test_l, dev)
    ref = np.load(Path(ck).parent / "predictions.npz")
    assert np.allclose(ref["probs"], pt, atol=1e-3), name
    np.savez(out / f"{name}.npz", yv=yv, pv=pv, yt=yt, pt=pt)
    print(name, "ok", flush=True)
