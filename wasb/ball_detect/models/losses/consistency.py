"""相邻窗口一致性损失：同一视频帧由两个重叠窗口预测，要求结果一致。

样例中心帧 t 的当前窗口是 ``[t-1, t, t+1]``（中间输出是 t），前一窗口是
``[t-2, t-1, t]``（最后一张输出也是 t）。两个窗口共享 t-1/t 两帧，只是上下文
不同；对同一帧的预测应当一致，这是最直接的"连续帧先验"监督。

只在中心帧有 GT 时计算（``y[:, 1]`` 非全零），避免把背景差异也拉进来。
这是训练期辅助项，推理时不需要第二个窗口，TRT 部署不变。
"""

from __future__ import annotations

import torch
import torch.nn as nn


def consistency_loss(pred_cur: torch.Tensor, y: torch.Tensor,
                     pred_prev: torch.Tensor, weight: float = 0.1,
                     mode: str = "mse", reduce: bool = True) -> torch.Tensor:
    """``weight * mean_visible(|pred_cur[:,1] - pred_prev[:,-1]|)``。

    Args:
        pred_cur: 当前窗口 ``[t-1,t,t+1]`` 的预测 ``(B,3,H,W)``（sigmoid）。
        y: 目标热图 ``(B,3,H,W)``，用来取中心帧可见性掩码。
        pred_prev: 前一窗口 ``[t-2,t-1,t]`` 的预测 ``(B,3,H,W)``。
        mode: ``mse`` 或 ``l1``。
    """
    if pred_cur.dim() != 4 or pred_prev.dim() != 4:
        return pred_cur.sum() * 0.0
    cur_t = pred_cur[:, 1]          # 当前窗口对帧 t 的预测
    prev_t = pred_prev[:, -1]       # 前一窗口对帧 t 的预测
    with torch.no_grad():
        visible = y[:, 1].flatten(1).amax(dim=1) > 0
    if not visible.any():
        return pred_cur.sum() * 0.0
    diff = (cur_t - prev_t).abs() if mode == "l1" else (cur_t - prev_t) ** 2
    per = diff.flatten(1).mean(dim=1)
    return weight * (per[visible].mean() if reduce else per)


class ConsistencyLoss(nn.Module):
    """nn.Module 包装。"""

    def __init__(self, weight: float = 0.1, mode: str = "mse"):
        super().__init__()
        self.weight = float(weight)
        self.mode = str(mode)

    def forward(self, pred_cur, y, pred_prev):
        return consistency_loss(pred_cur, y, pred_prev,
                                weight=self.weight, mode=self.mode)


__all__ = ["consistency_loss", "ConsistencyLoss"]
