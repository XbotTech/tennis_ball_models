"""模型组装层：模型 = backbone + decoder 的组合。"""

from __future__ import annotations

import torch.nn as nn


class HeatmapModel(nn.Module):
    """通用热图模型：串联 backbone（特征列表）与 decoder（特征 -> 热图）。"""

    def __init__(self, backbone: nn.Module, decoder: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder

    def forward(self, x):
        return self.decoder(self.backbone(x))


__all__ = ["HeatmapModel"]
