"""Dataset loading, preprocessing, splitting and augmentation.

Pipeline (see also the notebook):

1. ``load_metadata``  - read module_metadata.json into a DataFrame.
2. ``load_images``    - read all 20,000 JPEGs (24x40, grayscale) into one
                        uint8 array. The dataset is only ~19 MB in memory,
                        so loading it once is faster than reading from disk
                        every epoch.
3. ``stratified_split`` - fixed 70/15/15 train/val/test split, stratified
                        by class so that even Diode-Multi (175 images) is
                        present in every subset.
4. ``build_transform``  - per-model preprocessing:
       * convert to float in [0, 1]
       * (train only) data augmentation
       * resize to the model's input size (only the transfer model)
       * normalise (train-set statistics for the CNN, ImageNet statistics
         for the pretrained ResNet-18, which also needs 3 channels)
5. ``make_loaders``     - wrap everything into PyTorch DataLoaders.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from . import config as C


# --------------------------------------------------------------------------
# 1-2. Loading
# --------------------------------------------------------------------------
def load_metadata(data_dir: Path) -> pd.DataFrame:
    """Return a DataFrame with columns ``id, path, label_name, label``."""
    with open(Path(data_dir) / "module_metadata.json") as f:
        meta = json.load(f)
    rows = [
        {
            "id": int(k),
            "path": str(Path(data_dir) / v["image_filepath"]),
            "label_name": v["anomaly_class"],
        }
        for k, v in meta.items()
    ]
    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    unknown = set(df.label_name) - set(C.CLASS_NAMES)
    if unknown:
        raise ValueError(f"Unexpected classes in metadata: {unknown}")
    df["label"] = df.label_name.map(C.CLASS_NAMES.index).astype(int)
    return df


def load_images(paths, size=(C.IMAGE_HEIGHT, C.IMAGE_WIDTH)) -> np.ndarray:
    """Load images as an ``(N, H, W)`` uint8 array.

    All dataset images are already 24x40 grayscale; the resize is only a
    safeguard so that unexpected files cannot break batching.
    """
    h, w = size
    out = np.empty((len(paths), h, w), dtype=np.uint8)
    for i, p in enumerate(paths):
        img = Image.open(p).convert("L")
        if img.size != (w, h):
            img = img.resize((w, h), Image.Resampling.BILINEAR)
        out[i] = np.asarray(img)
    return out


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Images per class (in CLASS_NAMES order) with percentage share."""
    counts = df.label_name.value_counts().reindex(C.CLASS_NAMES).fillna(0).astype(int)
    return pd.DataFrame({"images": counts, "share_%": (100 * counts / counts.sum()).round(2)})


# --------------------------------------------------------------------------
# 3. Splitting and class weights
# --------------------------------------------------------------------------
def stratified_split(labels: np.ndarray, seed: int = C.SPLIT_SEED,
                     val_frac: float = C.VAL_FRACTION, test_frac: float = C.TEST_FRACTION):
    """Return index arrays ``(train_idx, val_idx, test_idx)``.

    The split is stratified and uses a fixed seed, so all models and all
    training seeds are evaluated on exactly the same test images.
    """
    idx = np.arange(len(labels))
    train_val, test = train_test_split(idx, test_size=test_frac, stratify=labels, random_state=seed)
    rel_val = val_frac / (1.0 - test_frac)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=labels[train_val],
                                  random_state=seed)
    return np.sort(train), np.sort(val), np.sort(test)


def compute_class_weights(train_labels: np.ndarray, num_classes: int = C.NUM_CLASSES,
                          power: float = 1.0) -> torch.Tensor:
    """Inverse-frequency weights ``w_c = (N / (K * n_c)) ** power``.

    A class with average frequency gets weight 1, rarer classes get larger
    weights. ``power=1`` is the same formula as scikit-learn's ``"balanced"``
    mode; ``power=0.5`` (square-root weighting) is a softer version.
    """
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("Every class needs at least one training sample")
    weights = (counts.sum() / (num_classes * counts)) ** power
    return torch.tensor(weights, dtype=torch.float32)


# --------------------------------------------------------------------------
# 4. Preprocessing / augmentation
# --------------------------------------------------------------------------
@dataclass
class NormStats:
    """Mean/std used by ``T.Normalize`` (one value per input channel)."""
    mean: tuple
    std: tuple


def train_pixel_stats(images_uint8: np.ndarray) -> NormStats:
    """Mean and std of training pixels after scaling to [0, 1]."""
    x = images_uint8.astype(np.float64) / 255.0
    return NormStats(mean=(float(x.mean()),), std=(float(x.std()),))


def norm_stats_for(model_name: str, train_images: np.ndarray | None = None) -> NormStats:
    if model_name == "cnn":
        if train_images is None:
            raise ValueError("The custom CNN is normalised with training-set statistics")
        return train_pixel_stats(train_images)
    return NormStats(mean=C.IMAGENET_MEAN, std=C.IMAGENET_STD)


def build_transform(model_name: str, train: bool, stats: NormStats,
                    input_size: tuple[int, int], aug: str = "full") -> T.Compose:
    """Preprocessing for one image tensor of shape ``(1, 40, 24)``, dtype uint8.

    ``aug`` selects the training augmentation preset (see ``C.AUGMENTATIONS``).
    """
    if aug not in C.AUGMENTATIONS:
        raise ValueError(f"aug must be one of {C.AUGMENTATIONS}")
    steps: list = [T.ToDtype(torch.float32, scale=True)]          # uint8 -> [0, 1]

    if train and aug == "flip":
        steps += [T.RandomHorizontalFlip(p=0.5), T.RandomVerticalFlip(p=0.5)]
    elif train and aug == "full":
        # Label-preserving augmentation for thermal module images:
        # mirroring does not change the fault type, a slight crop/zoom
        # simulates framing differences between drone shots, and
        # brightness/contrast jitter simulates different irradiance and
        # camera gain.
        steps += [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomResizedCrop((C.IMAGE_HEIGHT, C.IMAGE_WIDTH), scale=(0.85, 1.0),
                                ratio=(0.55, 0.65), antialias=True),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]

    if tuple(input_size) != (C.IMAGE_HEIGHT, C.IMAGE_WIDTH):
        steps.append(T.Resize(tuple(input_size), antialias=True))     # resizing

    if len(stats.mean) == 3:
        # Pretrained ImageNet models expect RGB: replicate the gray channel.
        steps.append(T.Lambda(_to_three_channels))

    steps.append(T.Normalize(mean=list(stats.mean), std=list(stats.std)))   # normalisation
    return T.Compose(steps)


def _to_three_channels(x: torch.Tensor) -> torch.Tensor:
    # Module-level function (not a lambda) so DataLoader workers can pickle it.
    return x.expand(3, -1, -1)


class ThermalDataset(Dataset):
    """In-memory dataset of uint8 images and integer labels."""

    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray, transform=None):
        self.images = torch.from_numpy(images_uint8).unsqueeze(1)  # (N, 1, H, W)
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i):
        x = self.images[i]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.labels[i]


# --------------------------------------------------------------------------
# 5. Bundled data module
# --------------------------------------------------------------------------
@dataclass
class DataBundle:
    df: pd.DataFrame
    images: np.ndarray
    labels: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray

    def split_table(self) -> pd.DataFrame:
        """Images per class in each subset (useful for the report)."""
        rows = {}
        for name, idx in [("train", self.train_idx), ("val", self.val_idx), ("test", self.test_idx)]:
            rows[name] = np.bincount(self.labels[idx], minlength=C.NUM_CLASSES)
        t = pd.DataFrame(rows, index=C.CLASS_NAMES)
        t["total"] = t.sum(axis=1)
        t.loc["Total"] = t.sum()
        return t


def load_data(data_dir=None, limit_per_class: int | None = None) -> DataBundle:
    """Load metadata + pixels and create the fixed stratified split.

    ``limit_per_class`` keeps at most that many images per class; it is only
    meant for quick smoke tests.
    """
    data_dir = C.find_data_dir(data_dir)
    df = load_metadata(data_dir)
    if limit_per_class:
        keep = np.concatenate([
            g.index.to_numpy()[np.random.default_rng(C.SPLIT_SEED).permutation(len(g))[:limit_per_class]]
            for _, g in df.groupby("label")])
        df = df.loc[np.sort(keep)].reset_index(drop=True)
    images = load_images(df.path.tolist())
    labels = df.label.to_numpy()
    tr, va, te = stratified_split(labels)
    return DataBundle(df, images, labels, tr, va, te)


def make_loaders(data: DataBundle, model_name: str, batch_size: int, input_size,
                 seed: int, num_workers: int = 0, aug: str = "full"):
    """Return ``(train_loader, val_loader, test_loader, norm_stats)``."""
    stats = norm_stats_for(model_name, data.images[data.train_idx])
    tf_train = build_transform(model_name, True, stats, input_size, aug)
    tf_eval = build_transform(model_name, False, stats, input_size)

    def ds(idx, tf):
        return ThermalDataset(data.images[idx], data.labels[idx], tf)

    g = torch.Generator().manual_seed(seed)   # reproducible shuffling
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  persistent_workers=num_workers > 0)
    train_loader = DataLoader(ds(data.train_idx, tf_train), shuffle=True, generator=g,
                              drop_last=False, **common)
    val_loader = DataLoader(ds(data.val_idx, tf_eval), shuffle=False, **common)
    test_loader = DataLoader(ds(data.test_idx, tf_eval), shuffle=False, **common)
    return train_loader, val_loader, test_loader, stats
