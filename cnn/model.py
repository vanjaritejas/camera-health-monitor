"""MobileNetV3-Small with two heads: cause (7-way) and severity (0..1)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class CamHealthNet(nn.Module):
    def __init__(self, num_causes: int = 7, pretrained: bool = True):
        super().__init__()
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        self.features = backbone.features          # outputs 576 channels
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.cause_head = nn.Sequential(nn.Flatten(), nn.Linear(576, 256), nn.Hardswish(),
                                        nn.Dropout(0.2), nn.Linear(256, num_causes))
        self.severity_head = nn.Sequential(nn.Flatten(), nn.Linear(576, 128), nn.Hardswish(), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor):
        f = self.pool(self.features(x))
        return self.cause_head(f), torch.sigmoid(self.severity_head(f)).squeeze(1)
