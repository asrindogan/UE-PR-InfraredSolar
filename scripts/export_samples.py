#!/usr/bin/env python3
"""Export sample images for the web frontend.

Picks ``--per-class`` random images of every class from the *test* split
(the same fixed split used for evaluation, so the models never saw them during
training) and copies them to ``app/frontend/samples/`` together with
``samples.json`` (file, image id, true label) and the dataset licence notice.

    .venv/bin/python scripts/export_samples.py

Sampling uses a fixed seed and no filtering on model correctness, so the
samples include images the models get wrong.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from infrared_solar import config as C  # noqa: E402
from infrared_solar.data import load_metadata, stratified_split  # noqa: E402

LICENSE_NOTICE = """\
Sample images from the InfraredSolarModules dataset
https://github.com/RaptorMaps/InfraredSolarModules

MIT License

Copyright (c) 2020 Raptor Maps, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="folder containing module_metadata.json")
    ap.add_argument("--out", default=str(ROOT / "app" / "frontend" / "samples"))
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_metadata(C.find_data_dir(args.data_dir))
    _, _, test_idx = stratified_split(df.label.to_numpy())
    test = df.iloc[test_idx]

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    samples = []
    for name in C.CLASS_NAMES:
        rows = test[test.label_name == name]
        for _, row in rows.iloc[np.sort(rng.choice(len(rows), args.per_class, replace=False))].iterrows():
            fname = f"{name.lower()}_{row.id}.jpg"
            shutil.copyfile(row.path, out / fname)
            samples.append({"file": fname, "id": int(row.id), "label": name})

    (out / "samples.json").write_text(json.dumps({"split": "test", "samples": samples}, indent=2) + "\n")
    (out / "LICENSE").write_text(LICENSE_NOTICE)
    print(f"Wrote {len(samples)} samples to {out}")


if __name__ == "__main__":
    main()
