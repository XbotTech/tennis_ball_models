"""输出头（按类别归拢）：特征 -> 热图 / 1D 坐标分类。"""

from .simcc import SimCCHead
from .unet_heatmap import UnetHeatmapDecoder

__all__ = ["UnetHeatmapDecoder", "SimCCHead"]
