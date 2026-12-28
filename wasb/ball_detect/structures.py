"""检测结果数据结构：box 后端给 bbox，heatmap 后端给 point（二者其一）。"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Detection:
    cls_id: int
    conf: float
    bbox: Optional[Tuple[float, float, float, float]] = None  # x1, y1, x2, y2（box 后端）
    point: Optional[Tuple[float, float]] = None  # cx, cy（heatmap 后端）

    def __post_init__(self):
        if not 0.0 <= float(self.conf) <= 1.0:
            raise ValueError(f"conf must be between 0 and 1, got {self.conf}")
        if self.cls_id < 0:
            raise ValueError(f"cls_id must be non-negative, got {self.cls_id}")
        if (self.bbox is None) == (self.point is None):
            raise ValueError("exactly one of bbox or point must be provided")
