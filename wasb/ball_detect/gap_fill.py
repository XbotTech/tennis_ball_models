"""轨迹后处理工具：连续空洞 mask、线性插值补帧、按 mask 插值。

这些函数同时被 rectifier 训练/评测和视频推理使用，放在独立模块里，
避免推理侧和修正侧各维护一份。

坐标约定：``preds`` 是 ``[(x, y) | None]``，单位为原图像素；
``None`` 表示该帧没有检测。
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

Pred = Optional[Tuple[float, float]]


def linear_fill_for_mask(preds: Sequence[Pred], mask: Sequence[bool],
                         max_gap: int = 10) -> List[Pred]:
    """只对 ``mask=True`` 的帧做线性插值（与 rectifier 修同一批帧）。

    两端都必须有可见检测；视频开头/结尾的空洞留空（插值无法外推）。
    用于把"原始线性插值"和 rectifier 的结果画在同一段视频上做对照。
    """
    out: List[Pred] = [None] * len(preds)
    n = len(preds)
    for t in range(n):
        if not mask[t]:
            continue
        i = t - 1
        while i >= 0 and preds[i] is None:
            i -= 1
        j = t + 1
        while j < n and preds[j] is None:
            j += 1
        if i >= 0 and j < n and (j - i - 1) <= max_gap:
            r = (t - i) / (j - i)
            out[t] = (preds[i][0] + (preds[j][0] - preds[i][0]) * r,
                      preds[i][1] + (preds[j][1] - preds[i][1]) * r)
    return out


def fill_gaps(preds: Sequence[Pred], max_gap: int = 5,
              blocked: Optional[Iterable[bool]] = None,
              max_step: Optional[float] = None) -> List[Pred]:
    """线性插值补齐长度 <= max_gap 的连续丢帧。

    只用于轨迹连续性和可视化，插值点不是真实检测；首尾之外的断档不补。
    ``blocked`` 为 True 的断档跳过（例如该段交给 rectifier 处理）。
    ``max_step`` 为单帧像素位移上限：空洞两端跨度过大时不补，避免画出飞线。
    """
    out: List[Pred] = list(preds)
    n = len(out)
    i = 0
    while i < n:
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < n and out[j] is None:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            if blocked is not None and any(blocked[k] for k in range(i - 1, j + 1)):
                i = j
                continue
            x0, y0 = out[i - 1]
            x1, y1 = out[j]
            dist = math.hypot(x1 - x0, y1 - y0)
            if max_step is not None and dist > max_step * (j - i + 1):
                i = j
                continue
            for k in range(i, j):
                r = (k - (i - 1)) / (j - (i - 1))
                out[k] = (x0 + (x1 - x0) * r, y0 + (y1 - y0) * r)
        i = j
    return out


def gap_mask(preds: Sequence[Pred], max_gap: int,
             height: Optional[float] = None,
             y_th_frac: float = 0.05) -> List[bool]:
    """标记 <=max_gap 帧、且球仍在画面内的连续空洞。

    与 TrackNetV3 ``generate_inpaint_mask`` 一致：
    - 内部空洞：前后两帧的预测 Y 都 > height*y_th_frac；
    - 视频开头的空洞：后一帧 Y > 阈值；
    - 球飞出画面的空洞不补（Y 很小）。
    """
    n = len(preds)
    mask = [False] * n
    th = float(height) * float(y_th_frac) if height else 0.0
    i = 0
    while i < n:
        if preds[i] is not None:
            i += 1
            continue
        j = i
        while j < n and preds[j] is None:
            j += 1
        if (j - i) <= max_gap:
            if i == 0 and j < n and preds[j][1] > th:
                for k in range(i, j):
                    mask[k] = True
            elif (i > 0 and j < n and preds[i - 1][1] > th
                  and preds[j][1] > th):
                for k in range(i, j):
                    mask[k] = True
        i = j
    return mask
