"""Project-wide constants and default experiment settings.

Everything that defines *what* an experiment is lives here, so the training
script, the figure script and the notebook all agree on class order, split
ratios, image sizes and file locations.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Candidate locations of the dataset folder (the one that contains
# module_metadata.json). The first existing one is used unless --data-dir or
# the INFRARED_SOLAR_DATA environment variable is given.
DATA_DIR_CANDIDATES = [
    PROJECT_ROOT / "InfraredSolarModules",
    Path("/kaggle/input/infrared-solar-modules/InfraredSolarModules"),
    Path("/kaggle/input/infrared-solar-modules"),
]

RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"          # one sub-folder per trained model
FIGURES_DIR = RESULTS_DIR / "figures"    # all saved figures
TABLES_DIR = RESULTS_DIR / "tables"      # CSV tables (classification reports, comparisons)


def find_data_dir(explicit: str | os.PathLike | None = None) -> Path:
    """Return the dataset directory that contains ``module_metadata.json``."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("INFRARED_SOLAR_DATA"):
        candidates.append(Path(os.environ["INFRARED_SOLAR_DATA"]))
    candidates += DATA_DIR_CANDIDATES
    for c in candidates:
        if (c / "module_metadata.json").is_file():
            return c
        # Allow pointing at a parent folder (e.g. a Kaggle input root).
        nested = list(c.glob("*/module_metadata.json")) if c.is_dir() else []
        if nested:
            return nested[0].parent
    # Kaggle mounts the dataset at a version-dependent depth, e.g.
    # /kaggle/input/infrared-solar-modules/2020-02-14_InfraredSolarModules/
    # InfraredSolarModules/module_metadata.json -> search recursively.
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        found = sorted(kaggle_input.rglob("module_metadata.json"))
        if found:
            return found[0].parent
    raise FileNotFoundError(
        "Could not find module_metadata.json. Pass --data-dir or set "
        "INFRARED_SOLAR_DATA. Tried: " + ", ".join(str(c) for c in candidates)
    )


# --------------------------------------------------------------------------
# Dataset facts
# --------------------------------------------------------------------------
# 12 output classes: 11 anomaly types + No-Anomaly, ordered by frequency.
CLASS_NAMES = [
    "No-Anomaly",
    "Cell",
    "Vegetation",
    "Diode",
    "Cell-Multi",
    "Shadowing",
    "Cracking",
    "Offline-Module",
    "Hot-Spot",
    "Hot-Spot-Multi",
    "Soiling",
    "Diode-Multi",
]
NUM_CLASSES = len(CLASS_NAMES)
NORMAL_CLASS = "No-Anomaly"
NORMAL_INDEX = CLASS_NAMES.index(NORMAL_CLASS)

# Native image size: 24 px wide x 40 px high, single channel (8-bit JPEG).
IMAGE_HEIGHT = 40
IMAGE_WIDTH = 24

# --------------------------------------------------------------------------
# Experiment defaults
# --------------------------------------------------------------------------
SPLIT_SEED = 42                  # fixed: every run uses the same split
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

DEFAULT_SEEDS = [0, 1, 2, 3, 4]  # 5 repeated runs per configuration

MODELS = ["cnn", "resnet18"]
LOSSES = ["standard", "weighted"]

# Training-set augmentation presets (see data.build_transform):
#   full  - flips + random resized crop + brightness/contrast jitter (default)
#   flip  - horizontal + vertical flips only (no resampling of the pixels)
#   none  - no augmentation
AUGMENTATIONS = ["full", "flip", "none"]

# Per-model training defaults (can be overridden from the command line).
MODEL_DEFAULTS = {
    # Custom CNN trained from scratch on native-resolution images.
    "cnn": dict(epochs=40, batch_size=128, lr=1e-3, weight_decay=1e-4, patience=8,
                input_size=(IMAGE_HEIGHT, IMAGE_WIDTH)),
    # ImageNet-pretrained ResNet-18, fine-tuned on images upscaled 4x
    # (aspect ratio kept) and replicated to 3 channels.
    "resnet18": dict(epochs=15, batch_size=64, lr=3e-4, weight_decay=1e-4, patience=4,
                     input_size=(160, 96)),
}

# ImageNet statistics (used to normalise inputs of the pretrained model).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def run_name(model: str, loss: str, seed: int) -> str:
    """Folder name for a single training run, e.g. ``cnn_weighted_s3``."""
    return f"{model}_{loss}_s{seed}"
