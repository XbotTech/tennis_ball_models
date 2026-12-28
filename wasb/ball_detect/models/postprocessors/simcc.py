"""SimCC 解码：1D x/y logits → 亚像素点（soft-argmax）。"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from ball_detect.letterbox import LetterboxTransform
from ball_detect.structures import Detection


def _soft_1d(logits: np.ndarray) -> Tuple[float, float]:
    """对 1D logits 做 soft-argmax。

    Returns:
        (pos, conf)：pos 为 bin 坐标（浮点），conf 为 softmax 峰值。
    """
    logits = np.asarray(logits, dtype=np.float32)
    logits = logits - logits.max()
    p = np.exp(logits)
    p = p / (p.sum() + 1e-9)
    idx = np.arange(p.shape[0], dtype=np.float32)
    pos = float(p @ idx)
    conf = float(p.max())
    return pos, conf


class SimCCDecoder:
    """SimCC 解码器：把 (pred_x, pred_y) 解码为 point 形式 Detection。"""

    def __init__(self, split_ratio: float = 2.0, input_size=(512, 288),
                 min_conf: float = 0.0, cls_id: int = 0):
        self.split_ratio = split_ratio
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self.min_conf = min_conf
        self.cls_id = cls_id

    def decode(self, pred_x: np.ndarray, pred_y: np.ndarray,
               img_shape: Sequence[int],
               transform: Optional[LetterboxTransform] = None) -> Optional[Detection]:
        """解码单个样本的 1D logits。

        Args:
            pred_x: (x_bins,) logits；pred_y: (y_bins,) logits。
            img_shape: 原图 (h, w)。仅在 ``transform`` 为 None 时用于按轴缩放。
            transform: 前处理用的 letterbox 变换；传了就按它做逆映射。

        Returns:
            point 形式 Detection；conf 低于 min_conf 时返回 None。
        """
        orig_h, orig_w = int(img_shape[0]), int(img_shape[1])
        x, xc = _soft_1d(pred_x)
        y, yc = _soft_1d(pred_y)
        conf = (xc + yc) / 2.0
        if conf < self.min_conf:
            return None
        # bin 坐标 -> 输入空间像素 -> 原图像素
        mx = x / self.split_ratio
        my = y / self.split_ratio
        if transform is not None:
            cx, cy = transform.model_to_raw(mx, my)
        else:
            cx = mx / self.input_w * orig_w
            cy = my / self.input_h * orig_h
        return Detection(cls_id=self.cls_id, conf=conf, point=(cx, cy))

    def decode_batch(self, pred_x: np.ndarray, pred_y: np.ndarray,
                     img_shape: Sequence[int],
                     transform: Optional[LetterboxTransform] = None) -> list:
        """解码一个 batch：``pred_x/pred_y`` 各为 ``(B, out_dim, bins)``。"""
        dets = []
        B, K = pred_x.shape[:2]
        for b in range(B):
            for k in range(K):
                d = self.decode(pred_x[b, k], pred_y[b, k], img_shape, transform)
                if d is not None:
                    dets.append(d)
        return dets


__all__ = ["SimCCDecoder", "_soft_1d"]
