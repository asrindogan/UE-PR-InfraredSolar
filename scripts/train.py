#!/usr/bin/env python3
"""Train the experiment grid: models x losses x seeds.

Examples
--------
Full grid (custom CNN + ResNet-18, standard + weighted, 5 seeds)::

    python scripts/train.py

Only the custom CNN, 3 seeds::

    python scripts/train.py --models cnn --seeds 0 1 2

Quick smoke test (50 images per class, 2 epochs)::

    python scripts/train.py --limit-per-class 50 --epochs 2 --seeds 0 --out results/smoke

Finished runs (folders containing metrics.json) are skipped unless
``--overwrite`` is given, so an interrupted grid can simply be restarted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from infrared_solar import config as C  # noqa: E402
from infrared_solar.data import load_data  # noqa: E402
from infrared_solar.engine import run_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="folder containing module_metadata.json")
    ap.add_argument("--out", default=str(C.RUNS_DIR), help="output folder for runs")
    ap.add_argument("--models", nargs="+", default=C.MODELS, choices=C.MODELS)
    ap.add_argument("--losses", nargs="+", default=C.LOSSES, choices=C.LOSSES)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.DEFAULT_SEEDS)
    ap.add_argument("--epochs", type=int, default=None, help="override per-model default")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default=None, help="cuda | cpu | mps (default: auto)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--limit-per-class", type=int, default=None, help="subsample for smoke tests")
    ap.add_argument("--no-pretrained", action="store_true", help="ResNet-18 from random init")
    ap.add_argument("--aug", default="full", choices=C.AUGMENTATIONS,
                    help="training augmentation preset (default: full)")
    ap.add_argument("--weight-power", type=float, default=1.0,
                    help="class weights = inverse frequency ** power (1 = balanced, 0.5 = sqrt)")
    ap.add_argument("--patience", type=int, default=None, help="early-stopping patience override")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    data = load_data(args.data_dir, limit_per_class=args.limit_per_class)
    print(f"Loaded {len(data.labels):,} images; split sizes "
          f"{len(data.train_idx)}/{len(data.val_idx)}/{len(data.test_idx)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data.split_table().to_csv(out / "split_distribution.csv")

    summary = []
    for model in args.models:
        for seed in args.seeds:
            for loss in args.losses:
                run_dir = out / C.run_name(model, loss, seed)
                if (run_dir / "metrics.json").exists() and not args.overwrite:
                    print(f"[{run_dir.name}] already done, skipping")
                    continue
                t0 = time.time()
                r = run_experiment(data, model, loss, seed, out_root=out, device=args.device,
                                   epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                                   num_workers=args.num_workers, pretrained=not args.no_pretrained,
                                   aug=args.aug, weight_power=args.weight_power,
                                   patience=args.patience)
                r["minutes"] = (time.time() - t0) / 60
                summary.append(r)
                print(f"[{run_dir.name}] finished in {r['minutes']:.1f} min\n")

    if summary:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
