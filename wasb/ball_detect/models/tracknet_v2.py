"""TrackNetV2（WASB 仓库的 U-Net 版，网球权重）忠实复刻。

模块名与官方 WASB-SBDT 的 ``unet2d.py`` / ``unet2d_parts.py`` 完全一致
（``inc`` / ``down1..3`` / ``up1..3`` / ``outc``），可直接加载
``tracknetv2_tennis_best.pth.tar``。

结构：3 层 U-Net（bn_first=False，即 Conv -> ReLU -> BN），输入 9 通道
（3 帧），输出 3 张 logits 热图（forward 返回 ``{0: logits}``，不 sigmoid）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, conv_bias=True, bn_first=True):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        if bn_first:
            self.double_conv = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True))
        else:
            self.double_conv = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(mid_channels),
                nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(out_channels))

    def forward(self, x):
        return self.double_conv(x)


class TripleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, conv_bias=True, bn_first=True):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        if bn_first:
            self.triple_conv = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True))
        else:
            self.triple_conv = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(mid_channels),
                nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(mid_channels),
                nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=conv_bias),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(out_channels))

    def forward(self, x):
        return self.triple_conv(x)


class Down(nn.Module):
    def __init__(self, n, in_channels, out_channels, bn_first=True):
        super().__init__()
        if n not in [2, 3]:
            raise ValueError("n must be 2 or 3")
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, bn_first=bn_first) if n == 2
            else TripleConv(in_channels, out_channels, bn_first=bn_first))

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, n, in1_channels, in2_channels, out_channels,
                 bilinear=True, mode='nearest', bn_first=True, halve_channel=True):
        super().__init__()
        if n not in [2, 3]:
            raise ValueError("n must be 2 or 3")
        if bilinear:
            if halve_channel:
                raise ValueError("halve_channel must be False if bilinear is True")
            if mode == 'nearest':
                self.up = nn.Upsample(scale_factor=2, mode='nearest')
            else:
                self.up = nn.Upsample(scale_factor=2, mode=mode, align_corners=True)
            if n == 2:
                self.conv = DoubleConv(in1_channels + in2_channels, out_channels, bn_first=bn_first)
            else:
                self.conv = TripleConv(in1_channels + in2_channels, out_channels, bn_first=bn_first)
        else:
            if halve_channel:
                self.up = nn.ConvTranspose2d(in1_channels, in1_channels // 2, kernel_size=2, stride=2)
                in1 = in1_channels // 2
            else:
                self.up = nn.ConvTranspose2d(in1_channels, in1_channels, kernel_size=2, stride=2)
                in1 = in1_channels
            if n == 2:
                self.conv = DoubleConv(in1 + in2_channels, out_channels, mid_channels=out_channels, bn_first=bn_first)
            else:
                self.conv = TripleConv(in1 + in2_channels, out_channels, mid_channels=out_channels, bn_first=bn_first)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class TrackNetV2(nn.Module):
    def __init__(self, n_channels: int = 9, n_classes: int = 3,
                 bilinear: bool = True, mode: str = 'nearest', halve_channel: bool = False):
        super().__init__()
        self.inc = DoubleConv(n_channels, 64, bn_first=False)
        self.down1 = Down(2, 64, 128, bn_first=False)
        self.down2 = Down(3, 128, 256, bn_first=False)
        self.down3 = Down(3, 256, 512, bn_first=False)
        self.up1 = Up(3, 512, 256, 256, bilinear=bilinear, mode=mode, bn_first=False, halve_channel=halve_channel)
        self.up2 = Up(2, 256, 128, 128, bilinear=bilinear, mode=mode, bn_first=False, halve_channel=halve_channel)
        self.up3 = Up(2, 128, 64, 64, bilinear=bilinear, mode=mode, bn_first=False, halve_channel=halve_channel)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        logits = self.outc(x)
        return {0: logits}


__all__ = ["TrackNetV2"]
