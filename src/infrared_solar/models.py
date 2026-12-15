"""Model definitions.

* ``ThermalCNN`` - the custom CNN trained from scratch. The *same*
  architecture is trained twice: once with standard cross-entropy and once
  with class-weighted cross-entropy (the two approaches compared in RQ1-RQ3).
* ``resnet18``   - ImageNet-pretrained ResNet-18 used as the transfer-learning
  comparison model; its final layer is replaced by a 12-class head.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models as tvm

from . import config as C


def _conv_block(c_in: int, c_out: int, dropout: float) -> nn.Sequential:
    """Two 3x3 conv layers (+BatchNorm+ReLU), then 2x2 max-pooling."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(dropout),
    )


class ThermalCNN(nn.Module):
    """Custom CNN for 1x40x24 thermal module images.

    Feature map sizes (H x W):
        input        1 x 40 x 24
        block 1     32 x 20 x 12
        block 2     64 x 10 x  6
        block 3    128 x  5 x  3
        flatten   1920
        fc         256  (ReLU, dropout 0.5)
        output      12  (logits; softmax is applied inside the loss)
    """

    def __init__(self, num_classes: int = C.NUM_CLASSES, in_channels: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(in_channels, 32, 0.10),
            _conv_block(32, 64, 0.10),
            _conv_block(64, 128, 0.20),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 5 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    @property
    def gradcam_layer(self) -> nn.Module:
        # Last conv layer of block 3 (before pooling): 5x3 would be too coarse,
        # this gives a 10x6 heat map.
        return self.features[2][3]


def _load_imagenet_weights(model: nn.Module) -> None:
    """Load ImageNet weights for ResNet-18.

    Without internet access (e.g. Kaggle with Internet off), place the file
    ``resnet18-f37072fd.pth`` (from https://download.pytorch.org/models/) in
    the torch hub cache, in the working directory or in any attached Kaggle
    input; it is found automatically.
    """
    from pathlib import Path

    weights = tvm.ResNet18_Weights.IMAGENET1K_V1
    fname = Path(weights.url).name                      # resnet18-f37072fd.pth
    hub = Path(torch.hub.get_dir()) / "checkpoints" / fname
    local = [hub, Path.cwd() / fname]
    if Path("/kaggle/input").is_dir():
        local += sorted(Path("/kaggle/input").rglob(fname))
    for p in local:
        if p.is_file():
            model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            return
    try:
        model.load_state_dict(weights.get_state_dict(progress=True))
    except Exception as e:  # no internet
        raise RuntimeError(
            f"Could not download the ImageNet weights ({weights.url}). Download {fname} "
            "elsewhere and attach it (e.g. as a Kaggle dataset), or run with --no-pretrained."
        ) from e


def resnet18(num_classes: int = C.NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained ResNet-18 with a new 12-class output layer.

    All layers are fine-tuned (the thermal domain is far from ImageNet, so
    freezing the backbone performs poorly).
    """
    model = tvm.resnet18(weights=None)
    if pretrained:
        _load_imagenet_weights(model)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    return model


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "cnn":
        return ThermalCNN()
    if name == "resnet18":
        return resnet18(pretrained=pretrained)
    raise ValueError(f"Unknown model {name!r}; choose from {C.MODELS}")


def gradcam_layer(model: nn.Module, name: str) -> nn.Module:
    """Layer whose activations/gradients are used for Grad-CAM."""
    if name == "cnn":
        return model.gradcam_layer
    if name == "resnet18":
        return model.layer4[-1]
    raise ValueError(name)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
