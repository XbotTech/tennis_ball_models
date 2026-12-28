"""
Geometry utility functions used across the basketball analysis pipeline.
"""

import math
import numpy as np


def angle_deg(a, b, c):
    """Compute angle ABC in degrees (angle at vertex B).

    Args:
        a, b, c: (x, y) coordinates of three points

    Returns:
        Angle in degrees, or None if points are degenerate
    """
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)

    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None

    cosang = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cosang = max(-1.0, min(1.0, cosang))
    return math.degrees(math.acos(cosang))


def compute_iou(box1, box2):
    """Compute Intersection over Union of two bounding boxes.

    Args:
        box1, box2: [x1, y1, x2, y2] format

    Returns:
        IoU value in [0.0, 1.0]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union


def merge_boxes(old_box, new_box, alpha=0.7):
    """Exponential moving average of bounding box coordinates.

    Args:
        old_box: [x1, y1, x2, y2]
        new_box: [x1, y1, x2, y2]
        alpha: weight for old box (higher = smoother)

    Returns:
        Merged [x1, y1, x2, y2] with integer coordinates
    """
    return [
        int(alpha * old_box[0] + (1 - alpha) * new_box[0]),
        int(alpha * old_box[1] + (1 - alpha) * new_box[1]),
        int(alpha * old_box[2] + (1 - alpha) * new_box[2]),
        int(alpha * old_box[3] + (1 - alpha) * new_box[3]),
    ]
