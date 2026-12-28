"""模型组装层：模型 = backbone + head 的组合。

组件（backbone/head/loss/postprocessor/detector）按类别放独立目录，
模型这里只做拼装。新增 backbone/head 在下面注册即可，不新增模型文件。
"""

from .backbones import CSPNeXtLite, VGGUnetBackbone
from .base import HeatmapModel
from .heads import SimCCHead, UnetHeatmapDecoder
from .tracknet_v4 import TrackNetV4

_BACKBONES = {"vgg_unet": VGGUnetBackbone, "csp": CSPNeXtLite}
_HEADS = {"unet_heatmap": UnetHeatmapDecoder, "simcc": SimCCHead}


def build_model(in_dim: int = 3, out_dim: int = 1, backbone: str = "vgg_unet",
                head: str = "unet_heatmap", base_width: int = 64,
                input_size=(512, 288), simcc_split_ratio: float = 2.0) -> HeatmapModel:
    """按名称拼装 backbone + head。

    ``head="unet_heatmap"`` 输出 2D 热图（需上采样）；
    ``head="simcc"`` 输出 1D x/y 坐标 logits（无上采样），
    取 backbone 最深特征 ``features[-1]``，其通道/stride 由 backbone 的
    ``out_channels/out_strides`` 提供。
    """
    if backbone not in _BACKBONES:
        raise ValueError(f"Unknown backbone: {backbone!r}")
    if head not in _HEADS:
        raise ValueError(f"Unknown head: {head!r}")

    bb = _BACKBONES[backbone](in_dim=in_dim, base_width=base_width)

    if head == "unet_heatmap":
        decoder = _HEADS[head](out_dim=out_dim, base_width=base_width)
    elif head == "simcc":
        decoder = _HEADS[head](
            in_channels=bb.out_channels[-1],
            out_dim=out_dim,
            input_size=input_size,
            stride=bb.out_strides[-1],
            split_ratio=simcc_split_ratio,
        )
    else:
        raise ValueError(f"Unknown head: {head!r}")

    return HeatmapModel(backbone=bb, decoder=decoder)


__all__ = ["HeatmapModel", "build_model", "TrackNetV4"]
