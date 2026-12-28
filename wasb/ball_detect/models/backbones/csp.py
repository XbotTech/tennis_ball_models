"""CSPNeXt-lite backbone（参考 RTMDet/RTMPose 的 CSPNeXt）。

结构：stem（stride 2）→ 3 个 stage（每个 = stride 2 下采样 + CSPLayer）。
输出 3 个特征 ``[c1, c2, c3]``，stride ``[2, 4, 8]``、通道 ``[64, 128, 256]``，
供 SimCC 头取 ``features[-1]``（stride 8）。

CSPLayer：1x1 升维后按通道对半分，一半直连、一半过 CSPNeXtBlock 堆叠，
concat 后 1x1 融合。CSPNeXtBlock = 1x1 降维 → 深度 3x3 → 1x1 升维 + 残差，
激活 SiLU。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvSiLU(nn.Module):
    """Conv2d + BatchNorm + SiLU。"""

    def __init__(self, in_ch: int, out_ch: int, k: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class CSPNeXtBlock(nn.Module):
    """1x1 降维 -> 深度 3x3 -> 1x1 升维 + 残差（RTMDet CSPNeXt block）。"""

    def __init__(self, channels: int, expand_ratio: float = 0.5):
        super().__init__()
        hidden = max(1, int(channels * expand_ratio))
        self.conv1 = ConvSiLU(channels, hidden, 1)
        self.dw = ConvSiLU(hidden, hidden, 3)
        self.conv2 = nn.Conv2d(hidden, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = self.conv2(self.dw(self.conv1(x)))
        return residual + self.bn2(x)


class CSPLayer(nn.Module):
    """CSP 层：split 后一支过 block、另一支直连，concat 后 1x1 融合。"""

    def __init__(self, in_ch: int, out_ch: int, num_blocks: int,
                 expand_ratio: float = 0.5):
        super().__init__()
        self.conv1 = ConvSiLU(in_ch, out_ch, 1)
        half = out_ch // 2
        self.blocks = nn.Sequential(
            *[CSPNeXtBlock(half, expand_ratio) for _ in range(num_blocks)])
        self.conv2 = nn.Conv2d(out_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        a, b = torch.split(x, x.size(1) // 2, dim=1)
        b = self.blocks(b)
        x = torch.cat([a, b], dim=1)
        return self.act(self.bn2(self.conv2(x)))


class CSPNeXtLite(nn.Module):
    """轻量 CSPNeXt，输出 stride [2, 4, 8] 的三级特征。"""

    # (out_channels, num_blocks)
    _stages = [(64, 3), (128, 6), (256, 6)]

    def __init__(self, in_dim: int = 3, base_width: int = 64):
        super().__init__()
        # stem: stride 2 -> ch 64
        self.stem = nn.Sequential(
            ConvSiLU(in_dim, base_width, 3, stride=2),
            ConvSiLU(base_width, base_width, 3),
        )
        self.out_channels = []
        self.out_strides = []

        ch = base_width
        stride = 2
        self.out_channels.append(ch)
        self.out_strides.append(stride)

        self.stages = nn.ModuleList()
        for out_ch, n_blocks in self._stages:
            stride *= 2
            stage = nn.Sequential(
                ConvSiLU(ch, out_ch, 3, stride=2),
                CSPLayer(out_ch, out_ch, n_blocks),
            )
            self.stages.append(stage)
            ch = out_ch
            self.out_channels.append(ch)
            self.out_strides.append(stride)

    def forward(self, x):
        outs = []
        x = self.stem(x)
        outs.append(x)
        for stage in self.stages:
            x = stage(x)
            outs.append(x)
        return outs


__all__ = ["CSPNeXtLite"]
