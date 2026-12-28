"""SimCC 离散 KL 散度损失（1D 高斯标签）。

参考 mmpose ``KLDiscretLoss``：对 x/y 两轴的 1D logits 做 log-softmax，
与目标高斯分布（按和归一化）求 KL 散度，两轴求和取平均。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_EPS = 1e-9


def simcc_loss(pred, target, beta: float = 1.0) -> torch.Tensor:
    """SimCC KL 损失。

    Args:
        pred: ``(pred_x, pred_y)``，各为 ``(B, out_dim, bins)`` 的未归一化 logits。
        target: ``(t_x, t_y)``，各为 ``(B, out_dim, bins)`` 的 1D 高斯标签。
        beta: logits 温度系数。

    Returns:
        标量 loss。
    """
    pred_x, pred_y = pred
    t_x, t_y = target
    loss = 0.0
    for p, t in ((pred_x, t_x), (pred_y, t_y)):
        log_p = F.log_softmax(p * beta, dim=-1)
        t = t / (t.sum(dim=-1, keepdim=True) + _EPS)
        loss = loss + torch.mean(F.kl_div(log_p, t, reduction='none').sum(dim=-1))
    return loss


__all__ = ["simcc_loss"]
