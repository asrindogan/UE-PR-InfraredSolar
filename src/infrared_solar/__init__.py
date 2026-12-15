"""Recognizing rare solar-panel faults in thermal images.

Standard vs class-weighted CNN training on the InfraredSolarModules dataset,
with an ImageNet-pretrained ResNet-18 as transfer-learning comparison.
"""

__all__ = ["config", "data", "models", "engine", "metrics", "results", "plots", "gradcam"]
