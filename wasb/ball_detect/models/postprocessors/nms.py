"""框级后处理：IoU 去重。"""

from __future__ import annotations

import numpy as np

from ball_detect.utils.geometry import compute_iou


def apply_nms(boxes, confs, iou_threshold: float = 0.4):
    """轻量 NMS 去重（YOLO26 end2end 无 NMS，推理后需手动去重）。

    Args:
        boxes: (N, 4) array-like，[x1, y1, x2, y2]
        confs: (N,) array-like，置信度分数
        iou_threshold: 两框 IoU 超过该阈值视为同一目标，只保留 conf 最高的

    Returns:
        keep 索引列表（按输入顺序），用于 boxes[keep] / confs[keep]
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    confs = np.asarray(confs, dtype=np.float64)
    n = len(boxes)
    if n == 0:
        return []
    order = np.argsort(-confs)  # conf 降序
    keep = []
    for i in order:
        bi = boxes[i]
        if not any(compute_iou(bi, boxes[j]) > iou_threshold for j in keep):
            keep.append(int(i))
    return sorted(keep)


__all__ = ["apply_nms"]
