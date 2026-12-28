"""SimCC 头：低分辨率特征 → 1D x/y 坐标分类（无上采样）。

参考 mmpose ``SimCCHead``（`SimCC <https://arxiv.org/abs/2107.03332>`_）。
取 backbone 最深特征 ``features[-1]``，1x1 卷积降到 ``out_dim``，展平空间维后
两个线性层分别预测 x/y 方向的 1D logits。bin 数 = ``input_size * split_ratio``
（split_ratio=2 得到 0.5px 亚像素量化），无需上采样，理论上比热图头更快。

数据协议：``forward(features) -> (pred_x, pred_y)``，其中
``pred_x: (B, out_dim, x_bins)``、``pred_y: (B, out_dim, y_bins)`` 为未归一化 logits。
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn


class SimCCHead(nn.Module):
    """SimCC 坐标分类头。"""

    def __init__(self, in_channels: int, out_dim: int = 1,
                 input_size: Sequence[int] = (512, 288),
                 stride: int = 8, split_ratio: float = 2.0):
        super().__init__()
        self.out_dim = out_dim
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.stride = stride
        self.split_ratio = split_ratio
        self.x_bins = int(round(self.input_size[0] * split_ratio))
        self.y_bins = int(round(self.input_size[1] * split_ratio))

        feat_h = self.input_size[1] // stride
        feat_w = self.input_size[0] // stride
        flatten_dims = feat_h * feat_w

        self.final_layer = nn.Conv2d(in_channels, out_dim, kernel_size=1)
        # 对 (B, out_dim, flatten_dims) 做线性映射（沿最后一维广播）
        self.mlp_head_x = nn.Linear(flatten_dims, self.x_bins)
        self.mlp_head_y = nn.Linear(flatten_dims, self.y_bins)

    def forward(self, features) -> Tuple[torch.Tensor, torch.Tensor]:
        x = features[-1]
        x = self.final_layer(x)      # (B, out_dim, H', W')
        x = torch.flatten(x, 2)      # (B, out_dim, H'*W')
        pred_x = self.mlp_head_x(x)  # (B, out_dim, x_bins)
        pred_y = self.mlp_head_y(x)  # (B, out_dim, y_bins)
        return pred_x, pred_y


__all__ = ["SimCCHead"]
