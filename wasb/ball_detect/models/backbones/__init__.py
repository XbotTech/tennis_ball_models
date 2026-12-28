"""backbone（特征提取器，按类别归拢）。"""

from .csp import CSPNeXtLite
from .hrnet import HRNet
from .tracknet_unet import V2EncoderDecoder
from .vgg_unet import VGGUnetBackbone, channel_widths

__all__ = ["VGGUnetBackbone", "CSPNeXtLite", "V2EncoderDecoder", "HRNet", "channel_widths"]
