"""TrackNetV2 加权 BCE 损失（难例加权）。"""

from __future__ import annotations

import torch
import torch.nn as nn

_EPS = 1e-7


def wbce_loss(y_pred: torch.Tensor, y: torch.Tensor, reduce: bool = True,
              positive_weight: float | torch.Tensor = 1.0) -> torch.Tensor:
    """难例加权 BCE（照搬 TrackNetV3 ``utils/metric.py`` 公式）。

    正例（y≈1）权重 (1-ŷ)²，负例（y≈0）权重 ŷ²，无显式正负比例项。

    Args:
        y_pred: 预测概率（sigmoid 后，值域 [0,1]），任意 shape（通常 (N, out_dim, H, W)）。
        y: 标签，与 y_pred 同 shape。
        reduce: True 返回标量（全元素 mean）；False 返回 (N, out_dim)。

    Returns:
        loss 张量。
    """
    y_pred = torch.clamp(y_pred, _EPS, 1.0)
    pos = torch.square(1 - y_pred) * y * torch.log(y_pred)
    if isinstance(positive_weight, torch.Tensor) or positive_weight != 1.0:
        pos = pos * positive_weight
    loss = (-1.0) * (
        pos
        + torch.square(y_pred) * (1 - y) * torch.log(torch.clamp(1 - y_pred, _EPS, 1.0))
    )
    if reduce:
        return torch.mean(loss)
    return torch.mean(torch.flatten(loss, start_dim=2), 2)


def wbce_neg_weighted(y_pred: torch.Tensor, y: torch.Tensor,
                      neg_weight: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    """WBCE + 背景项逐像素权重（用于「静止区是可信负样本」的先验）。

    只对负样本项加权，正样本项保持不变：

        loss = -( (1-p)²·y·log p + w·p²·(1-y)·log(1-p) )

    ``neg_weight`` 应 ≥ 1：运动区取 1.0（与未加权 WBCE 完全一致，不削弱），
    静止区取 1+alpha（见 ``train_wasb`` 里的 ``motion_weight``）。不做归一化，
    因此背景项整体会放大 ``mean(neg_weight) ≤ 1+alpha`` 倍——有界变化，
    且不会像旧版独立抑制项（top-k mean）那样出现无界量级。

    Args:
        y_pred: sigmoid 后的预测概率。
        y: 高斯热图软标签，与 ``y_pred`` 同 shape。
        neg_weight: 可广播到 ``y_pred`` 的逐像素权重（应已 detach）。
        reduce: True 返回标量（全元素 mean）；False 返回 (N, out_dim)。
    """
    y_pred = torch.clamp(y_pred, _EPS, 1.0)
    pos = torch.square(1 - y_pred) * y * torch.log(y_pred)
    neg = (torch.square(y_pred) * (1 - y) * neg_weight
           * torch.log(torch.clamp(1 - y_pred, _EPS, 1.0)))
    loss = -(pos + neg)
    if reduce:
        return torch.mean(loss)
    return torch.mean(torch.flatten(loss, start_dim=2), 2)


class WBCELoss(nn.Module):
    """加权 BCE 损失（多尺度 + auto_weight，对齐官方 WASB 的 ``WBCELoss``）。

    forward 接收 dict：``inputs = {scale: 预测热图}``、``targets = {scale: 标签}``。
    ``auto_weight=True`` 时每个尺度一个可学习权重（不确定度加权，Kendall 多任务学习）；
    ``False`` 时各尺度权重恒为 1.0，等价于逐尺度 wbce 求和。

    注意：当前单尺度训练仍用 ``wbce_loss`` 函数，本类为多尺度训练预留。
    """

    def __init__(self, auto_weight: bool = False, scales=(0,)):
        super().__init__()
        self.auto_weight = auto_weight
        if auto_weight:
            self._ws = nn.ParameterDict({
                f"loss_w_s{s}": nn.Parameter(torch.zeros(1)) for s in scales
            })
        else:
            self._ws = {f"loss_w_s{s}": 1.0 for s in scales}

    def forward(self, inputs, targets):
        loss_acc = 0.0
        for scale in inputs.keys():
            pred = torch.clamp(inputs[scale], _EPS, 1.0)
            loss = (-1.0) * (
                torch.square(1 - pred) * targets[scale] * torch.log(pred)
                + torch.square(pred) * (1 - targets[scale])
                * torch.log(torch.clamp(1 - pred, _EPS, 1.0))
            )
            loss = torch.mean(loss)
            w = self._ws[f"loss_w_s{scale}"]
            if self.auto_weight:
                loss_acc = loss_acc + loss * torch.exp(-w) + w
            else:
                loss_acc = loss_acc + loss * w
        return loss_acc


__all__ = ["wbce_loss", "wbce_neg_weighted", "WBCELoss"]
