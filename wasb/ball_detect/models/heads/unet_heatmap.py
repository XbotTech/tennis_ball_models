"""U-Net 上采样 decoder（backbone 特征列表 -> 热图）。

数据协议：``forward(features) -> (B, out_dim, H, W)``，值域 [0,1]。
``features`` 为 backbone 输出 [c1, c2, c3, c4]，按位置取 skip 连接。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ball_detect.utils.nn import Double2DConv, Triple2DConv


class UnetHeatmapDecoder(nn.Module):
    """U-Net 上采样路径 + 1x1 + sigmoid，输出热图。"""

    def __init__(self, out_dim: int, base_width: int = 64):
        super().__init__()
        w = base_width
        self.up_block_1 = Triple2DConv(8 * w + 4 * w, 4 * w)
        self.up_block_2 = Double2DConv(4 * w + 2 * w, 2 * w)
        self.up_block_3 = Double2DConv(2 * w + w, w)
        self.predictor = nn.Conv2d(w, out_dim, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, features):
        c1, c2, c3, c4 = features
        x = self.up_block_1(torch.cat([self.upsample(c4), c3], dim=1))
        x = self.up_block_2(torch.cat([self.upsample(x), c2], dim=1))
        x = self.up_block_3(torch.cat([self.upsample(x), c1], dim=1))
        return self.sigmoid(self.predictor(x))


__all__ = ["UnetHeatmapDecoder"]
