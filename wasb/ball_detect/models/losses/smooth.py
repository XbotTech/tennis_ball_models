"""轨迹平滑辅助损失：对 3 张输出热图的软坐标做**二阶差分**惩罚。

⚠️ 与 ``motion.py`` 的分工（那边有一阶位移 hinge）：

- ``motion_loss``：罚 ``|p_t - p_{t-1}| > v_max``，只拦"瞬移"，**允许折线**
  （落地/击球速度方向突变）；
- 本条 ``smooth_loss``：罚二阶差分 ``|p_{t-1} - 2p_t + p_{t+1}|``，即轨迹的
  "折角/抖动"。它**会**碰到真实落地点/击球点 —— 所以默认用 **Huber + 大 delta**
  （只对明显不平滑的部分给线性惩罚）并且可设 cap；也可以切 ``mode: hinge``
  只罚超过门限的加速度。

建议：先只和遮挡训练一起用（中间帧被遮挡时，用两侧帧约束估计位置最合理），
在 event_test（含大量 bounce/hit）上确认不伤 P/R 后再单独启用。

预测坐标与 GT 坐标都用同一个 ``soft_peak_coord``（见 coord.py），所以接口
``loss_fn(pred, y)`` 不变；不可见帧由 GT 热图全零自动掩掉。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .coord import DEFAULT_THRESH, soft_peak_coord

DEFAULT_DELTA = 20.0     # px（模型空间）；加速度小于它基本不罚
DEFAULT_CAP = 100.0      # 单组三帧的惩罚上限，防极端帧主导梯度


def smooth_loss(y_pred: torch.Tensor, y: torch.Tensor,
                delta: float = DEFAULT_DELTA, thresh: float = DEFAULT_THRESH,
                mode: str = "huber", weight: float = 1.0,
                cap: float = DEFAULT_CAP, reduce: bool = True,
                pred_mass: float = 1.0, pred_peak: float = 0.9) -> torch.Tensor:
    """``weight * mean( robust(|p_{t-1} - 2p_t + p_{t+1}|) )``。

    Args:
        y_pred: 预测热图 ``(B, T, H, W)``（sigmoid 后），T >= 3。
        y: 目标热图 ``(B, T, H, W)``；不可见帧为全零，会被掩掉。
        delta: Huber 的 delta（px）或 hinge 门限。
        thresh: ``soft_peak_coord`` 软阈值。
        mode: ``huber`` / ``hinge`` / ``l2``。
        cap: 单组惩罚上限（px）；<=0 不截断。
    """
    if y_pred.shape[1] < 3:
        return y_pred.sum() * 0.0

    # 只对「预测本身可靠」的帧生效：否则模型在没学会定位的帧（新数据/遮挡帧）
    # 上会被平滑项推着压低置信度来“消除”损失（v5_temporal 第一版发散原因）。
    p_coord, p_valid = soft_peak_coord(y_pred, thresh,
                                       min_mass=pred_mass, min_peak=pred_peak)
    with torch.no_grad():
        _, g_valid = soft_peak_coord(y, thresh)

    valid = p_valid & g_valid
    # 连续三帧都有效才算一组；跨漏检帧的二阶差分没有意义
    triple = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
    if not triple.any():
        return y_pred.sum() * 0.0

    acc = p_coord[:, 2:] - 2.0 * p_coord[:, 1:-1] + p_coord[:, :-2]  # (B,T-2,2)
    a = acc.norm(dim=-1)                                              # (B,T-2)
    if mode == "hinge":
        per = torch.clamp(a - float(delta), min=0.0)
    elif mode == "l2":
        per = a ** 2
    else:  # huber
        per = F.huber_loss(a, torch.zeros_like(a), delta=float(delta),
                           reduction="none")
    if cap and cap > 0:
        per = per.clamp(max=float(cap))

    n = triple.sum().clamp_min(1)
    return weight * (per[triple].sum() / n if reduce else per)


class SmoothLoss(nn.Module):
    """nn.Module 包装，便于按 config 构造。"""

    def __init__(self, delta: float = DEFAULT_DELTA, thresh: float = DEFAULT_THRESH,
                 mode: str = "huber", weight: float = 1.0, cap: float = DEFAULT_CAP,
                 pred_mass: float = 1.0, pred_peak: float = 0.9,
                 start_epoch: int = 0):
        super().__init__()
        self.delta = float(delta)
        self.thresh = float(thresh)
        self.mode = str(mode)
        self.weight = float(weight)
        self.cap = float(cap)
        self.pred_mass = float(pred_mass)
        self.pred_peak = float(pred_peak)
        # warmup：预测在训练初期不可靠时（新数据域尤甚），smooth 会把噪声当
        # 平滑约束、甚至推出“压低置信度”的退化解。start_epoch 之前不启用。
        self.start_epoch = int(start_epoch)
        self.active = self.start_epoch <= 0

    def set_epoch(self, epoch: int):
        self.active = int(epoch) >= self.start_epoch

    def forward(self, y_pred, y):
        return smooth_loss(y_pred, y, delta=self.delta, thresh=self.thresh,
                           mode=self.mode, weight=self.weight, cap=self.cap,
                           pred_mass=self.pred_mass, pred_peak=self.pred_peak)


__all__ = ["smooth_loss", "SmoothLoss", "DEFAULT_DELTA", "DEFAULT_CAP"]
