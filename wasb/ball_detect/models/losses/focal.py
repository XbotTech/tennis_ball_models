"""Focal binary cross-entropy。"""

from __future__ import annotations

import torch

_EPS = 1e-7


def focal_loss(y_pred: torch.Tensor, y: torch.Tensor, gamma: float = 2.0,
               alpha: float | None = None, reduce: bool = True) -> torch.Tensor:
    """Focal BCE。

    ``p_t = y*ŷ + (1-y)*(1-ŷ)``，``loss = -(1-p_t)^γ * log(p_t)``；
    可选 ``alpha`` 作为正例权重（负例权重 1-alpha）。

    Args:
        y_pred: 预测概率，值域 [0,1]。
        y: 标签，值域 [0,1]。
        gamma: 聚焦系数。
        alpha: 正例平衡权重（None 表示不启用）。
        reduce: True 返回标量，False 返回 (N, out_dim)。
    """
    y_pred = torch.clamp(y_pred, _EPS, 1.0)
    p_t = y * y_pred + (1 - y) * (1 - y_pred)
    loss = torch.pow(1 - p_t, gamma) * (-torch.log(p_t))
    if alpha is not None:
        at = y * alpha + (1 - y) * (1 - alpha)
        loss = at * loss
    if reduce:
        return torch.mean(loss)
    return torch.mean(torch.flatten(loss, start_dim=2), 2)


__all__ = ["focal_loss"]
