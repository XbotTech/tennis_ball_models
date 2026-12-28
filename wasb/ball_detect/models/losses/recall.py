"""召回导向辅助损失（Tversky）。

WBCE 是逐像素平均，正样本像素只占热图的极小一部分；当背景/负帧样本很多时，
召回容易被稀释。Tversky 直接在「正像素集合」上算：

    T = TP / (TP + α·FP + β·FN)

β > α 时更惩罚漏检（FN），即召回导向。默认 α=0.3、β=0.7。
部署零成本：只在训练时算，不改网络输出/解码。

**window（2026-12-14 修复）**：球盘只有约 20 个像素，整图 640×360 有 23 万像素；
整图 Tversky 的 FP 项会把几乎所有背景像素都算进来，等价于一个按像素数目放大
几百倍的 FP 权重：实测背景像素梯度占球像素的 12.8%，并且 0.05 的辅助权重在
微调时（WBCE 已饱和）反而成为主梯度。``window > 0`` 时改为每个正样本通道
在 GT 质心周围 ``window×window`` 的窗口内计算，FP 只统计球附近，背景不再参与；
窗口内仍保留 α=0.2 / β=0.8 的召回导向。

参考: Salehi et al., "Tversky loss function for image segmentation using
3D fully convolutional deep networks", MLMI 2017.
"""

from __future__ import annotations

import torch

_EPS = 1e-3


def _tversky_terms(y_pred32: torch.Tensor, y32: torch.Tensor,
                   alpha: float, beta: float, dims) -> torch.Tensor:
    tp = (y_pred32 * y32).sum(dim=dims)
    fn = ((1.0 - y_pred32) * y32).sum(dim=dims)
    fp = (y_pred32 * (1.0 - y32)).sum(dim=dims)
    return 1.0 - (tp + _EPS) / (tp + alpha * fp + beta * fn + _EPS)


def _local_tversky(y_pred32: torch.Tensor, y32: torch.Tensor,
                   alpha: float, beta: float, window: int) -> torch.Tensor:
    """逐样本、逐输出通道的局部 Tversky（以 GT 质心为中心的 window×window）。"""
    n, c, h, w = y32.shape
    half = window // 2
    losses = []
    for i in range(n):
        for ch in range(c):
            target = y32[i, ch]
            if float(target.sum()) <= 0.0:
                continue
            ys, xs = torch.where(target > 0)
            cy = int(ys.float().mean().item())
            cx = int(xs.float().mean().item())
            y0, y1 = max(0, cy - half), min(h, cy + half + 1)
            x0, x1 = max(0, cx - half), min(w, cx + half + 1)
            p = y_pred32[i:i + 1, ch:ch + 1, y0:y1, x0:x1]
            t = y32[i:i + 1, ch:ch + 1, y0:y1, x0:x1]
            losses.append(_tversky_terms(p, t, alpha, beta, (-1, -2, -3)).reshape(()))
    return torch.stack(losses) if losses else y_pred32.sum() * 0.0


def _batched_local_mean(pred, target, alpha, beta, window):
    """Gather GT-centered patches on device. Zero padding excludes out-of-frame pixels."""
    h, w = target.shape[-2:]
    labels = target.flatten(0, 1)
    mask = (labels > 0).float()
    count = mask.sum((1, 2))
    x = torch.arange(w, device=target.device)
    y = torch.arange(h, device=target.device)
    cx = ((mask.sum(1) * x).sum(1) / count.clamp_min(1)).long()
    cy = ((mask.sum(2) * y).sum(1) / count.clamp_min(1)).long()
    half = window // 2
    offsets = torch.arange(-half, half + 1, device=target.device)
    ix = cx[:, None, None] + offsets[None, None, :]
    iy = cy[:, None, None] + offsets[None, :, None]
    inside = ((ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)).flatten(1)
    index = (ix + iy * w).clamp(0, h * w - 1).flatten(1)
    p = pred.flatten(0, 1).flatten(1).gather(1, index) * inside
    t = labels.flatten(1).gather(1, index) * inside
    losses = _tversky_terms(p, t, alpha, beta, (-1,))
    present = count > 0
    return (losses * present).sum() / present.sum().clamp_min(1)


def tversky_loss(y_pred: torch.Tensor, y: torch.Tensor, alpha: float = 0.3,
                 beta: float = 0.7, reduce: bool = True,
                 window: int = 0, batched: bool = False) -> torch.Tensor:
    """逐样本 Tversky 损失，返回 ``1 - T`` 的均值。

    Args:
        y_pred: sigmoid 后的概率热图，shape (N, out_dim, H, W)。
        y: 目标热图（高斯或二值圆盘），与 y_pred 同 shape，值域 [0,1]。
        alpha: FP 权重。
        beta: FN 权重（> alpha 即召回导向）。
        reduce: True 返回标量；False 返回每个正样本通道的损失（局部模式）或
            (N,)（整图模式）。
        window: 0 = 整图；>0 = 每个球只在其 GT 质心周围 window×window 内计算。
            heatmap 上球盘只有约 20 px，整图模式的 FP 项会被 23 万背景像素放大，
            建议训练时用 33。
    """
    # AMP 下 y_pred/y 可能是 fp16；求和会溢出（>65504），必须转 fp32 再累加。
    y_pred32 = y_pred.float()
    y32 = y.float()
    if window and window > 0:
        if reduce and batched:
            return _batched_local_mean(y_pred32, y32, alpha, beta, int(window))
        loss = _local_tversky(y_pred32, y32, alpha, beta, int(window))
        if not reduce:
            return loss
        return loss.mean() if loss.numel() else y_pred32.sum() * 0.0

    dims = tuple(range(1, y_pred32.dim()))
    loss = _tversky_terms(y_pred32, y32, alpha, beta, dims)
    # 全负样本（tp=fn=0）上 Tversky 退化，梯度 ~ 1/eps，容易爆 NaN：
    # 这些样本直接不参与该损失（背景监督由 WBCE 负责）。
    has_pos = y32.sum(dim=dims) > 0
    if has_pos.any():
        loss = loss[has_pos]
    else:
        loss = loss[:0]
    if not reduce:
        return loss
    return loss.mean() if loss.numel() else y_pred32.sum() * 0.0


__all__ = ["tversky_loss"]
