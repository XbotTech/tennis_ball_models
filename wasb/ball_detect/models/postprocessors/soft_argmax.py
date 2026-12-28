"""热图 -> 亚像素点的 soft-argmax 解码（后处理）。"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from ball_detect.letterbox import LetterboxTransform
from ball_detect.structures import Detection


def _soft_argmax(heatmap: np.ndarray, radius: int = 5) -> Tuple[float, float, float]:
    """热图峰值 + 邻域 soft-argmax 亚像素定位。

    先取 argmax 峰值位置（对背景噪声鲁棒），再在峰值邻域内做 soft-argmax
    细化到亚像素；避免全局 soft-argmax 被整图低强度背景把质心拉到中心。

    Returns:
        (x, y, conf)：x/y 为热图坐标（浮点），conf 为热图峰值。
    """
    h, w = heatmap.shape
    idx = int(np.argmax(heatmap))
    py, px = int(idx // w), int(idx % w)
    conf = float(heatmap[py, px])

    x0 = max(0, px - radius)
    x1 = min(w, px + radius + 1)
    y0 = max(0, py - radius)
    y1 = min(h, py + radius + 1)
    crop = np.clip(heatmap[y0:y1, x0:x1], 0.0, None)
    total = float(crop.sum())
    if total <= 0.0:
        return float(px), float(py), conf

    p = crop / total
    xs = np.arange(x0, x1, dtype=np.float32)
    ys = np.arange(y0, y1, dtype=np.float32)
    x = float(p.sum(axis=0) @ xs)
    y = float(p.sum(axis=1) @ ys)
    return x, y, conf


class SoftArgmaxDecoder:
    """热图解码器（soft-argmax），产出 point 形式 Detection。"""

    def __init__(self, min_conf: float = 0.1, cls_id: int = 0):
        self.min_conf = min_conf
        self.cls_id = cls_id

    def decode(self, heatmap: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """解码单张 (H, W) 热图。

        Returns:
            (x, y, conf)（热图坐标）；峰值低于 min_conf 时返回 None（无球）。
        """
        x, y, conf = _soft_argmax(heatmap)
        if conf < self.min_conf:
            return None
        return x, y, conf

    def decode_batch(self, pred: torch.Tensor, img_shape: Sequence[int],
                     cls_ids: Optional[Sequence[int]] = None,
                     min_conf: Optional[float] = None,
                     transform: Optional[LetterboxTransform] = None,
                     ) -> List[Detection]:
        """解码一个 batch 的模型输出。

        Args:
            pred: (B, out_dim, H, W) 模型输出（sigmoid 后）。
            img_shape: 原图 (h, w)。仅在 ``transform`` 为 None 时用于按轴缩放。
            cls_ids: 允许的类别集合（None = 全部，当前每通道视为同一类）。
            min_conf: 覆盖实例默认的置信度阈值。
            transform: 前处理用的 letterbox 变换。**传了就按它做逆映射**；
                不传则退回旧的按轴缩放（``x/out_w*orig_w``）。热图链路应始终传。

        Returns:
            point 形式 Detection 列表。
        """
        if min_conf is None:
            min_conf = self.min_conf
        orig_h, orig_w = int(img_shape[0]), int(img_shape[1])
        pred = pred.detach().cpu().numpy()
        dets: List[Detection] = []
        if cls_ids is not None and self.cls_id not in set(cls_ids):
            return dets
        for b in range(pred.shape[0]):
            for c in range(pred.shape[1]):
                hm = pred[b, c]
                out_h, out_w = hm.shape
                res = self.decode(hm)
                if res is None:
                    continue
                x, y, conf = res
                if conf < min_conf:
                    continue
                if transform is not None:
                    cx, cy = transform.model_to_raw(x, y)
                else:
                    cx = x / out_w * orig_w
                    cy = y / out_h * orig_h
                dets.append(Detection(cls_id=self.cls_id, conf=conf, point=(cx, cy)))
        return dets


__all__ = ["SoftArgmaxDecoder", "_soft_argmax"]
