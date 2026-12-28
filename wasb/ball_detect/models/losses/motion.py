"""轨迹连续性辅助损失：惩罚相邻帧的**位移越界**（球不会瞬移）。

**物理依据（这条决定了损失的形式，改之前先读）**

真实球的轨迹：**位置连续，但速度可以突变**。落地/击球那一刻轨迹是折线 —— 方向突然变，
但**位移仍然是有限的**。所以：

    ✅ 该约束的是「相邻帧位移有界」  |p_t - p_{t-1}| <= v_max
    ❌ 不该约束的是「光滑 / 匀变速」  二阶、三阶差分在折点处分别是突变、发散，
                                     用它们当损失会**惩罚真实的落地点和击球点**

一阶约束有个很好的性质：**它天然允许折线，只拦住瞬移。**

**实测数据（2026-10-16，模型空间 512x288 像素）**

    数据集                    相邻帧对   中位   P90    P99   P99.9    最大
    event_test（真实标注）      2574     2.9   14.8   38.3   52.7     56.1
    train_tennis_v1（伪标注）  19108     2.7    9.5   77.6  271.8    376.3

真实标注里球一帧最多走 **56.1px**；而 train_tennis_v1 的伪标注里有 **376px**（画面宽度的 73%，
按 30fps 折合时速 4000 公里 —— 物理上不可能）。**这些飞点是从模型自己的预测里来的，
再被写进标签、喂回训练，形成闭环**。光换更强的模型重标解决不了（实测 245 -> 159，
改善 35% 但没根治），所以要在损失层面打断。

**为什么是 hinge 而不是直接罚位移**：`relu(d - v_max)` 在 v_max 以内**完全不管**，
正常飞行、快速球、折点全部放行，只在越界时才给梯度。直接罚 |Δp| 会压制正常运动。

**和 coord.py 的关系**：依赖同一个 `soft_peak_coord`（可微坐标）。所以这项损失和
`coord` 是同一类"用已有热图输出算辅助监督"的零部署成本项 —— 推理时完全不参与。

**已知局限**：预测全平（漏检）的帧坐标会退化，用 GT 可见性 + 预测有效性双重掩码排除；
但真正的漏检本身由 WBCE 监督，这项损失不代劳。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .coord import DEFAULT_THRESH, soft_peak_coord

# 真实标注里球一帧的最大位移是 56.1px（见模块 docstring），留一点余量取 60。
# 这个数**依赖 512x288 的模型空间**，换分辨率要重算（跑 tmp/stat_motion.py 那类统计）。
DEFAULT_V_MAX = 60.0
DEFAULT_CAP = 200.0      # 单对位移的惩罚上限（px），防止个别极端帧主导梯度


def motion_loss(y_pred: torch.Tensor, y: torch.Tensor,
                v_max: float = DEFAULT_V_MAX, thresh: float = DEFAULT_THRESH,
                mode: str = "l1", weight: float = 1.0, cap: float = DEFAULT_CAP,
                reduce: bool = True) -> torch.Tensor:
    """``weight * mean( clamp( relu(|p_t - p_{t-1}| - v_max) ) )``，只对越界部分给梯度。

    Args:
        y_pred: 预测热图 ``(B, T, H, W)``（sigmoid 后），T >= 2。
        y: 目标热图 ``(B, T, H, W)``；不可见帧为全零，会被掩掉。
        v_max: 位移门限（px，热图空间）。以内完全不管，超出才罚。
        thresh: ``soft_peak_coord`` 的软阈值（见 coord.py 的实测依据）。
        mode: ``l1``（推荐，对个别极端帧更稳）或 ``l2``。
        cap: 单对惩罚上限（px）；<=0 表示不截断。
    """
    p_coord, p_valid = soft_peak_coord(y_pred, thresh)      # (B,T,2), (B,T)
    with torch.no_grad():
        _, g_valid = soft_peak_coord(y, thresh)             # 只在 GT 可见处计算

    valid = g_valid & p_valid
    # 相邻两帧都有效才算一对 —— 跨过漏检帧的"位移"不是真实运动
    pair = valid[:, 1:] & valid[:, :-1]                     # (B, T-1)
    if not pair.any():
        return y_pred.sum() * 0.0                           # 保持计算图

    d = (p_coord[:, 1:] - p_coord[:, :-1]).norm(dim=-1)     # (B, T-1) 位移
    excess = torch.clamp(d - float(v_max), min=0.0)         # hinge：以内为 0
    per = excess if mode == "l1" else excess ** 2
    if cap and cap > 0:
        per = per.clamp(max=float(cap))
    # 除以总对数（含未越界的 0），而不是只对越界对取均值 —— 否则越界对越少，
    # 每对的平均惩罚反而越大，梯度尺度随 batch 剧烈波动。
    n = pair.sum().clamp_min(1)
    return weight * (per[pair].sum() / n if reduce else per)


class MotionLoss(nn.Module):
    """nn.Module 包装，便于按 config 构造。"""

    def __init__(self, v_max: float = DEFAULT_V_MAX, thresh: float = DEFAULT_THRESH,
                 mode: str = "l1", weight: float = 1.0, cap: float = DEFAULT_CAP):
        super().__init__()
        self.v_max = float(v_max)
        self.thresh = float(thresh)
        self.mode = str(mode)
        self.weight = float(weight)
        self.cap = float(cap)

    def forward(self, y_pred, y):
        return motion_loss(y_pred, y, v_max=self.v_max, thresh=self.thresh,
                           mode=self.mode, weight=self.weight, cap=self.cap)


__all__ = ["motion_loss", "MotionLoss", "DEFAULT_V_MAX", "DEFAULT_CAP"]
