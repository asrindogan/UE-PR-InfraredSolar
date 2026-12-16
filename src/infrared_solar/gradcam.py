"""Grad-CAM (Selvaraju et al., 2017) for the trained classifiers.

Grad-CAM weights the feature maps of a convolutional layer by the average
gradient of the target class score, sums them and applies ReLU. The result
is a coarse heat map of the image regions that drove the decision; it is
upsampled to the input size for display.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model.eval()
        self._acts = None
        self._grads = None
        self._h1 = layer.register_forward_hook(self._save_acts)

    def _save_acts(self, _m, _inp, out):
        # Store activations and attach a tensor hook for their gradient
        # (more robust than module backward hooks with in-place ReLUs).
        self._acts = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_grads)

    def _save_grads(self, grad):
        self._grads = grad.detach()

    def remove(self):
        self._h1.remove()

    def __call__(self, x: torch.Tensor, target: int | None = None):
        """``x``: one preprocessed image ``(C, H, W)``.

        Returns ``(heatmap HxW in [0,1], predicted class, probabilities)``.
        """
        x = x.unsqueeze(0).requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits, 1)[0].detach().cpu().numpy()
        pred = int(logits.argmax(1))
        cls = pred if target is None else int(target)
        logits[0, cls].backward()

        weights = self._grads.mean(dim=(2, 3), keepdim=True)          # (1, K, 1, 1)
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))       # (1, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.cpu().numpy().astype(np.float32), pred, probs
