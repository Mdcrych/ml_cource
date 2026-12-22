"""Rotation model for the text block (ConvNeXt-Tiny, trained by train/colab/train_rot.py).

Predicts by how many degrees (counter-clockwise, 0..360) a block is turned; the pipeline turns it back by that angle.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import convnext_tiny


def to_square(grey: np.ndarray) -> np.ndarray:
    h, w = grey.shape
    side = max(h, w)
    out = np.full((side, side), int(np.median(grey)), np.uint8)
    out[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = grey
    return out


class RotationModel:
    def __init__(self, path: str | Path, device: str | None = None):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.bins, self.res, self.mean, self.std = state["bins"], state["res"], state["mean"], state["std"]
        model = convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, self.bins)
        model.load_state_dict(state["model"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.eval().to(self.device)

    @torch.inference_mode()
    def angle(self, image: np.ndarray) -> float:
        """Degrees counter-clockwise the block is turned by (0 = upright, 180 = upside down)."""
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        small = cv2.resize(to_square(grey), (self.res, self.res), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = torch.from_numpy((small - self.mean) / self.std)[None, None].repeat(1, 3, 1, 1).to(self.device)
        p = self.model(x).float().softmax(-1)[0].cpu()
        best = int(p.argmax())
        idx = torch.tensor([(best + k) % self.bins for k in (-2, -1, 0, 1, 2)])
        ang = idx.float() * (360 / self.bins)
        w = p[idx]
        x_, y_ = (w * torch.cos(torch.deg2rad(ang))).sum(), (w * torch.sin(torch.deg2rad(ang))).sum()
        return float(torch.rad2deg(torch.atan2(y_, x_))) % 360
