"""Grad-CAM: which pixels pushed the model towards "defect"?

The gradients of the defect score with respect to the last convolutional feature map tell
how important each channel is; a weighted sum of the channels gives a coarse heatmap.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from defect.transforms import preprocess


def last_conv_layer(model: torch.nn.Module) -> torch.nn.Module:
    convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    if not convs:
        raise ValueError("Grad-CAM needs a model with convolution layers")
    return convs[-1]


def grad_cam(model: torch.nn.Module, image: Image.Image, image_size: int, target_class: int = 1) -> np.ndarray:
    """Heatmap in [0, 1] with shape (image_size, image_size)."""
    model.eval()
    layer = last_conv_layer(model)
    stored: dict[str, torch.Tensor] = {}

    def keep_activation(_module, _inputs, output):
        stored["activation"] = output
        output.register_hook(lambda grad: stored.__setitem__("gradient", grad))

    handle = layer.register_forward_hook(keep_activation)
    try:
        x = torch.from_numpy(preprocess(image, image_size))[None].requires_grad_(True)
        model.zero_grad()
        model(x)[0, target_class].backward()
    finally:
        handle.remove()

    weights = stored["gradient"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * stored["activation"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(image_size, image_size), mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / cam.max().clamp(min=1e-8)).detach().numpy()


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    from matplotlib import colormaps

    size = cam.shape[::-1]
    base = np.asarray(image.convert("RGB").resize(size), dtype=np.float32) / 255
    heat = colormaps["jet"](cam)[..., :3]
    blended = (1 - alpha) * base + alpha * heat
    return Image.fromarray((blended * 255).astype(np.uint8))
