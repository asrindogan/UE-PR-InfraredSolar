#!/usr/bin/env python3
"""Classify thermal module images with a trained checkpoint.

    python scripts/predict.py results/runs/cnn_weighted_s0/model.pt img1.jpg img2.jpg
    python scripts/predict.py results/runs/cnn_weighted_s0/model.pt img.jpg --top 3 --json

The checkpoint stores the model type, input size and normalisation
statistics, so the exact training-time preprocessing is reproduced. The
``Predictor`` class is what the web backend imports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from infrared_solar import config as C  # noqa: E402
from infrared_solar.data import NormStats, build_transform  # noqa: E402
from infrared_solar.engine import get_device, load_checkpoint  # noqa: E402


class Predictor:
    def __init__(self, checkpoint, device=None):
        self.device = get_device(device)
        self.model, self.cfg = load_checkpoint(checkpoint, self.device)
        self.class_names = self.cfg.get("class_names", C.CLASS_NAMES)
        self.transform = build_transform(
            self.cfg["model"], False,
            NormStats(tuple(self.cfg["norm_mean"]), tuple(self.cfg["norm_std"])),
            tuple(self.cfg["input_size"]))

    def preprocess(self, image) -> torch.Tensor:
        """PIL image / path / uint8 array -> model input tensor."""
        if not isinstance(image, Image.Image):
            image = Image.open(image) if isinstance(image, (str, Path)) else Image.fromarray(np.asarray(image))
        image = image.convert("L").resize((C.IMAGE_WIDTH, C.IMAGE_HEIGHT), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).unsqueeze(0)
        return self.transform(x)

    @torch.no_grad()
    def predict(self, images, top: int = 3) -> list[dict]:
        x = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        probs = torch.softmax(self.model(x), 1).cpu().numpy()
        out = []
        for p in probs:
            order = np.argsort(p)[::-1]
            out.append({
                "prediction": self.class_names[order[0]],
                "confidence": float(p[order[0]]),
                "is_faulty": self.class_names[order[0]] != C.NORMAL_CLASS,
                "top": [{"class": self.class_names[i], "probability": float(p[i])} for i in order[:top]],
                "probabilities": {c: float(v) for c, v in zip(self.class_names, p)},
            })
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", action="store_true", help="print full JSON output")
    args = ap.parse_args()

    pred = Predictor(args.checkpoint, args.device)
    results = pred.predict(args.images, args.top)
    if args.json:
        print(json.dumps([{"image": i, **r} for i, r in zip(args.images, results)], indent=2))
        return
    print(f"model: {pred.cfg['model']} ({pred.cfg['loss']} loss, seed {pred.cfg['seed']})")
    for img, r in zip(args.images, results):
        tops = ", ".join(f"{t['class']} {t['probability']:.2f}" for t in r["top"])
        print(f"{img}: {r['prediction']} ({r['confidence']:.2f})  [{tops}]")


if __name__ == "__main__":
    main()
