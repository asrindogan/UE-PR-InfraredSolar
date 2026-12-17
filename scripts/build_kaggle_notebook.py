#!/usr/bin/env python3
"""Build a self-contained Kaggle notebook.

Kaggle cannot clone this (private) repository, so this script takes
``notebooks/InfraredSolar.ipynb`` and inserts ``%%writefile`` cells that
recreate ``src/infrared_solar/*.py`` and ``scripts/make_figures.py`` inside
``/kaggle/working``. The result, ``notebooks/InfraredSolar_kaggle.ipynb``,
only needs the dataset attached as input.

Re-run after changing any source file:

    .venv/bin/python scripts/build_kaggle_notebook.py
"""

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "InfraredSolar.ipynb"
DST = ROOT / "notebooks" / "InfraredSolar_kaggle.ipynb"
FILES = sorted((ROOT / "src" / "infrared_solar").glob("*.py")) + [ROOT / "scripts" / "make_figures.py"]


def main():
    nb = nbformat.read(SRC, as_version=4)
    new = [nbformat.v4.new_markdown_cell(
        "## Project code\n\n"
        "Kaggle cannot clone the project repository, so the cells below write the project's Python modules "
        "(`src/infrared_solar/`) and the figure script into the working directory. "
        "They are generated from the repository by `scripts/build_kaggle_notebook.py`, so do not edit them here.\n\n"
        "**Kaggle settings:** attach the dataset *marcosgabriel/infrared-solar-modules* "
        "(Add Input) and set Accelerator to **GPU T4 x2**. ResNet-18 needs its ImageNet weights: either turn "
        "Internet on, or attach a dataset containing `resnet18-f37072fd.pth`. Run with "
        "*Save Version → Save & Run All* so that `/kaggle/working/results` is kept as output.")]
    new.append(nbformat.v4.new_code_cell(
        "import os\nos.makedirs('src/infrared_solar', exist_ok=True)\nos.makedirs('scripts', exist_ok=True)"))
    for f in FILES:
        rel = f.relative_to(ROOT).as_posix()
        new.append(nbformat.v4.new_code_cell(f"%%writefile {rel}\n" + f.read_text()))

    # Insert after the title cell.
    nb.cells = nb.cells[:1] + new + nb.cells[1:]
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
    nbformat.write(nb, DST)
    print(f"wrote {DST} ({len(FILES)} embedded files, {len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
