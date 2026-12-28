"""辅助坐标损失（「选项 B」）：直接惩罚「可微期望坐标」与 GT 的偏差。

**动机**：WBCE 是逐像素的损失。把 ``sigma=2.5`` 的高斯平移 0.3px，逐像素值几乎不变，
损失几乎不动 —— 所以网络**没有被逼着**把峰值精确落到标签上，残留 0.3~0.9px 偏差
它"不在乎"。本损失把坐标误差直接变成梯度。

**关键设计（有实测依据，改动前先读）**：

1. **不能用朴素的全局期望。** 实测 v5 的热图做全图 ``softmax(hm*beta)`` 期望，
   即便锐化到 β=200 也只有 MDE 5.67px —— 整图背景激活把质心拉向画面中心，
   喂回去就是垃圾梯度。
2. **必须先砍背景**：``relu(hm - thresh)`` 只保留球峰。实测 ``thresh=0.7`` 时
   MDE 0.92px，**优于 DARK 解码的 1.15px**。
3. **用 relu 而非硬阈值**是为了**处处可微**：低于阈值的像素梯度为 0、高于的为 1，
   函数本身连续，反向传播不会断。
4. **GT 坐标不另取**，用同一个算子从**目标热图**推出来 —— 对高斯 ``relu(g-0.7)``
   保留的是以真中心为圆心的对称圆盘，其质心即真中心（实测偏差 ~0.01px）。
   这样**不用改数据集接口**，``loss_fn(pred, y)`` 的签名保持不变。

已知局限：预测全平（漏检）时该帧的坐标梯度为 0，只贡献损失数值不贡献梯度 ——
所以它**不能替代** WBCE 的"哪里有球"监督，只能作为**辅助项**。
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["soft_peak_coord", "coord_loss", "CoordLoss", "DEFAULT_THRESH",
           "DEFAULT_CAP"]

DEFAULT_THRESH = 0.7
DEFAULT_CAP = 4.0        # px（热图空间）；容差是 4px，超过它说明定位已经错了，
                         # 不必让它在损失里占权重


def soft_peak_coord(heatmap: torch.Tensor, thresh: float = DEFAULT_THRESH,
                    min_mass: float = 0.0, min_peak: float = 0.0):
    """``(..., H, W)`` 热图 -> ``((..., 2) 坐标, (...,) 有效掩码)``。

    坐标在**热图像素空间**（x∈[0,W-1], y∈[0,H-1]），与解码器同口径。
    全可微：``relu(hm-thresh)`` 的梯度在阈值上下分别是 1 / 0。

    ``min_mass`` / ``min_peak`` 是**可靠性门限**（默认 0 = 不过滤）：
    只有 ``sum(relu(hm-thresh)) >= min_mass`` 且 ``max(hm) >= min_peak`` 的帧
    才标记为 valid。smooth loss 用它们排除"预测本身不可靠"的帧，避免把噪声
    当平滑约束（v5_temporal 第一版发散的直接原因）。
    """
    h, w = heatmap.shape[-2:]
    dev, dt = heatmap.device, heatmap.dtype
    xs = torch.arange(w, device=dev, dtype=dt)
    ys = torch.arange(h, device=dev, dtype=dt)

    weight = torch.clamp(heatmap - thresh, min=0.0)          # 软阈值，可微
    total = weight.sum(dim=(-2, -1))                          # (...,)
    valid = total > 0
    if min_mass > 0:
        valid = valid & (total >= float(min_mass))
    if min_peak > 0:
        valid = valid & (heatmap.amax(dim=(-2, -1)) >= float(min_peak))
    # ⚠️ 分母必须 detach + 设下限：坐标对权重的梯度含 1/total。
    # 预测只有零星像素刚过阈值时 total 可能小到 1e-6，梯度会到 1e8 量级，
    # 直接让训练发散（2026-10-20 v5_temporal 实测：epoch 4 塌缩、epoch 16 NaN）。
    # total >= 1 时与真实质心完全一致；只有极弱预测会被缩小分母（此时坐标本来
    # 也不可靠，valid/p_valid 会把它排除）。
    denom = total.detach().clamp_min(1.0)

    col = weight.sum(dim=-2)                                  # 沿 y 求和 -> (..., W)
    row = weight.sum(dim=-1)                                  # 沿 x 求和 -> (..., H)
    cx = (col * xs).sum(dim=-1) / denom
    cy = (row * ys).sum(dim=-1) / denom
    return torch.stack([cx, cy], dim=-1), valid


def coord_loss(y_pred: torch.Tensor, y: torch.Tensor,
               thresh: float = DEFAULT_THRESH, mode: str = "l1",
               weight: float = 1.0, reduce: bool = True,
               cap: float = DEFAULT_CAP) -> torch.Tensor:
    """``weight * mean(clamp(|coord(pred) - coord(target)|, max=cap))``。

    两道防护，都有实测依据（2026-10-13，v5 权重跑真实训练批次）：

    1. **掩码 = GT 可见 且 预测在该帧也有超阈值质量**（``g_valid & p_valid``）。
       若预测全平（没有像素 > thresh），期望会退化成 (0,0)，与球的距离虚高到
       ~300px。实测：正常帧该距离只有 **0.37~0.85px**，但没有超阈值质量的帧
       会虚高到 **180~290px** —— 那种帧的信号无意义，必须排除。
       （漏检本身由 WBCE 监督，不需这项损失代劳。）
    2. **单帧截断 ``cap``**：即便过了掩码，仍可能有"背景块也超阈值"的帧给出
       1~2 个数量级偏大的值。截断同时把那些帧的梯度也归零，避免重尾喂噪声。

    Args:
        y_pred: 预测热图 ``(B, T, H, W)``（sigmoid 后）。
        y: 目标热图 ``(B, T, H, W)``；不可见帧为全零，会被掩掉。
        thresh: 软阈值（见模块 docstring 的实测依据）。
        mode: ``l1`` 或 ``l2``。
        cap: 单帧误差上限（px，热图空间）。
    """
    p_coord, p_valid = soft_peak_coord(y_pred, thresh)
    with torch.no_grad():
        g_coord, g_valid = soft_peak_coord(y, thresh)

    mask = g_valid & p_valid
    if not mask.any():
        return y_pred.sum() * 0.0            # 保持计算图，返回 0

    diff = p_coord[mask] - g_coord[mask]
    per = (diff ** 2).sum(dim=-1) if mode == "l2" else diff.abs().sum(dim=-1)
    if cap and cap > 0:
        per = per.clamp(max=float(cap))
    return weight * (per.mean() if reduce else per)


class CoordLoss(nn.Module):
    """nn.Module 包装，便于按 config 构造。"""

    def __init__(self, thresh: float = DEFAULT_THRESH, mode: str = "l1",
                 weight: float = 1.0, cap: float = DEFAULT_CAP):
        super().__init__()
        self.thresh = float(thresh)
        self.mode = str(mode)
        self.weight = float(weight)
        self.cap = float(cap)

    def forward(self, y_pred: torch.Tensor, y: torch.Tensor,
                reduce: bool = True) -> torch.Tensor:
        return coord_loss(y_pred, y, thresh=self.thresh, mode=self.mode,
                          weight=self.weight, reduce=reduce, cap=self.cap)
