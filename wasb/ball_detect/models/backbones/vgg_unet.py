"""VGG 式 U-Net encoder（backbone），输出带 skip 的特征列表。

数据协议：``forward(x) -> [c1, c2, c3, c4]``，从浅到深（空间尺寸递减、
通道递增）。decoder 按位置取 skip 连接，通道数由 ``channel_widths`` 对齐。
"""

from __future__ import annotations

import torch.nn as nn

from ball_detect.utils.nn import Double2DConv, Triple2DConv


def channel_widths(base_width: int = 64) -> list[int]:
    """返回 backbone 各层输出通道 [w, 2w, 4w, 8w]。"""
    w = base_width
    return [w, 2 * w, 4 * w, 8 * w]


class VGGUnetBackbone(nn.Module):
    """VGG 式下采样 encoder。

    输出顺序为 [c1, c2, c3, bottleneck]，空间尺寸依次减半。
    """

    def __init__(self, in_dim: int, base_width: int = 64):
        super().__init__()
        w = base_width
        self.down_block_1 = Double2DConv(in_dim, w)
        self.down_block_2 = Double2DConv(w, 2 * w)
        self.down_block_3 = Triple2DConv(2 * w, 4 * w)
        self.bottleneck = Triple2DConv(4 * w, 8 * w)
        self.pool = nn.MaxPool2d((2, 2), stride=(2, 2))
        # 供 head 装配层查询：各输出特征的通道与下采样倍率
        self.out_channels = [w, 2 * w, 4 * w, 8 * w]
        self.out_strides = [1, 2, 4, 8]

    def forward(self, x):
        c1 = self.down_block_1(x)
        c2 = self.down_block_2(self.pool(c1))
        c3 = self.down_block_3(self.pool(c2))
        c4 = self.bottleneck(self.pool(c3))
        return [c1, c2, c3, c4]


__all__ = ["VGGUnetBackbone", "channel_widths"]
