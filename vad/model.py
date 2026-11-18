"""3D CNN backbones from torchvision, pretrained on Kinetics-400 and fine-tuned for incident classes."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.models import video as tvv

# Kinetics-400 normalisation used by torchvision's video models
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)

ARCHS = {
    "r3d_18": (tvv.r3d_18, tvv.R3D_18_Weights.KINETICS400_V1),
    "r2plus1d_18": (tvv.r2plus1d_18, tvv.R2Plus1D_18_Weights.KINETICS400_V1),
    "mc3_18": (tvv.mc3_18, tvv.MC3_18_Weights.KINETICS400_V1),
}


def build_model(num_classes: int, arch: str = "r3d_18", pretrained: bool = True, freeze_until: str | None = "layer3",
                dropout: float = 0.3) -> nn.Module:
    """Load a backbone, replace the classifier head, and optionally freeze the early blocks.

    Freezing stem..layer2 (``freeze_until="layer3"``) keeps generic motion features from Kinetics and trains only
    the last block + head, which works well with the small number of labelled incident videos.
    """
    ctor, weights = ARCHS[arch]
    model = ctor(weights=weights if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    if freeze_until:
        trainable = False
        for name, module in model.named_children():
            if name == freeze_until:
                trainable = True
            for p in module.parameters():
                p.requires_grad = trainable
    return model


def to_tensor(clip: np.ndarray) -> torch.Tensor:
    """uint8 (T, H, W, 3) -> normalised float tensor (3, T, H, W)."""
    x = torch.from_numpy(clip).float().div_(255.0).permute(3, 0, 1, 2)
    return (x - MEAN) / STD


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
