"""TrackNetV4（ICASSP 2025, github.com/TrackNetV4/TrackNetV4）复刻。

按官方 TensorFlow 实现构建，可加载由 ``data/convert_keras_tracknetv4.py``
转换的官方 ``.keras`` 权重（网球）。

与官方实现一致的关键点：
1. 卷积顺序 **Conv → ReLU → BN**，且 Conv **带 bias**（与常见的 BN→ReLU 相反）；
2. motion prompt 用标量 ``a``/``b`` + power-normalization 公式；
3. motion 融合发生在**输出层**（1×1 conv 出 3 通道 logits 后逐帧调制）；
4. motion prompt 算灰度差前要反归一化回 [0,1]，这一步的 mean/std 必须与**下游
   实际喂进来的那套归一化**一致（官方是 ``(x/255 - 0.45) / 0.225``，作为默认值）。
   换了归一化不改这里，帧差会被静默缩放，attention map 的对比度跟着被压扁。

与官方实现的**唯一刻意偏离**：归一化层用标准 ``nn.BatchNorm2d``（逐通道），
而不是官方的 W 维归一化。官方 ``BatchNormalization()`` 漏写了 ``axis``，Keras
默认 ``axis=-1``，在 ``data_format='channels_first'``（张量 ``[B,C,H,W]``）下
落到了**宽度维 W**——每个列位置一个统计量，几乎肯定是官方笔误。

代价实测（288x512 / AMP / AdamW / batch=8 / RTX 5060 Laptop 8G）：
官方 W 维写法在 autocast 下把跨 batch 统计升成 fp32，峰值显存顶到卡的 96%，
allocator 撞上限后 1.60 s/step；标准 BN 峰值 77%，0.427 s/step，快 3.75x。
因此官方权重里那 17 层 BN 参数（长度 W）加载时跳过并重新初始化，卷积核权重
照常继承（同官方 ``train.py`` 里 ``load_weights(..., skip_mismatch=True)`` 的做法）。

输入 ``[B, 9, H, W]``（3 帧 × 3 通道 RGB，channels_first），
输出 ``[B, 3, H, W]`` 的 sigmoid 热图。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# 官方预处理：(x/255 - 0.45) / 0.225，三通道同一套 mean/std
OFFICIAL_MEAN = (0.45, 0.45, 0.45)
OFFICIAL_STD = (0.225, 0.225, 0.225)


def _channel_view(values) -> torch.Tensor:
    """3 通道的序列 -> [1,1,3,1,1]，供 [B,T,3,H,W] 广播。"""
    t = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    if t.numel() != 3:
        raise ValueError(f"mean/std 需要 3 个通道的值，收到 {t.numel()} 个")
    return t.view(1, 1, 3, 1, 1)


class MotionPromptLayer(nn.Module):
    """官方 motion prompt：帧差 → power normalization → attention map。

    两个可学习标量 ``a``(init 0.1) / ``b``(init 0.0)，对应官方权重
    ``motion_prompt_layer/vars/0,1``。

    ``mean``/``std`` 是**下游实际喂进来的那套输入归一化**，本层按
    ``x/255 = frames * std + mean`` 反解回 [0,1]。默认取官方那套，
    因此官方权重路径逐位复现。自己微调时若换了归一化（如 /255 即 mean=0/std=1），
    必须把同一套值传进来：否则帧差整体被缩放，``|diff|`` 与噪声底
    ``0.6·tanh(b)`` 的相对比例失准，attention map 会被压向饱和。
    """

    def __init__(self, a_init: float = 0.1, b_init: float = 0.0,
                 mean=None, std=None):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(a_init)))
        self.b = nn.Parameter(torch.tensor(float(b_init)))
        self.register_buffer("norm_mean", _channel_view(OFFICIAL_MEAN if mean is None else mean),
                             persistent=False)
        self.register_buffer("norm_std", _channel_view(OFFICIAL_STD if std is None else std),
                             persistent=False)
        self.register_buffer("gray_scale", _channel_view([0.299, 0.587, 0.114]),
                             persistent=False)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [B, T, 3, H, W] -> attention [B, T-1, H, W]。"""
        norm = frames * self.norm_std + self.norm_mean  # 反归一化回 [0,1]
        gray = (norm * self.gray_scale).sum(dim=2)  # [B,T,H,W]
        diff = gray[:, 1:] - gray[:, :-1]  # [B,T-1,H,W]
        # power normalization: sigmoid(5/(0.45|tanh a|+0.1) * (|diff| - 0.6 tanh b))
        scale = 5.0 / (0.45 * torch.abs(torch.tanh(self.a)) + 1e-1)
        shift = 0.6 * torch.tanh(self.b)
        return torch.sigmoid(scale * (torch.abs(diff) - shift))


def _conv_relu_bn(in_ch: int, out_ch: int, w: int, kernel: int = 3) -> nn.Sequential:
    """官方卷积块：Conv(bias=True) → ReLU → BatchNorm2d。

    算子顺序和 conv bias 都保持官方原样；``w`` 保留在签名里是为了和官方的调用点
    对齐（官方那版用它当 W 维 BN 的参数长度），本实现不再使用。
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=True),
        nn.ReLU(inplace=True),
        nn.BatchNorm2d(out_ch),
    )


class OfficialBackbone(nn.Module):
    """官方 U-Net backbone（4 层编码 + 3 层解码，输出 3 通道 logits）。"""

    def __init__(self, in_channels: int = 9, base: int = 64,
                 height: int = 288, width: int = 512):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        w1, w2, w3, w4 = width, width // 2, width // 4, width // 8
        self.enc1 = nn.Sequential(_conv_relu_bn(in_channels, c1, w1), _conv_relu_bn(c1, c1, w1))
        self.enc2 = nn.Sequential(_conv_relu_bn(c1, c2, w2), _conv_relu_bn(c2, c2, w2))
        self.enc3 = nn.Sequential(_conv_relu_bn(c2, c3, w3), _conv_relu_bn(c3, c3, w3), _conv_relu_bn(c3, c3, w3))
        self.enc4 = nn.Sequential(_conv_relu_bn(c3, c4, w4), _conv_relu_bn(c4, c4, w4), _conv_relu_bn(c4, c4, w4))
        self.pool = nn.MaxPool2d(2, 2)
        self.dec1 = nn.Sequential(_conv_relu_bn(c4 + c3, c3, w3), _conv_relu_bn(c3, c3, w3), _conv_relu_bn(c3, c3, w3))
        self.dec2 = nn.Sequential(_conv_relu_bn(c3 + c2, c2, w2), _conv_relu_bn(c2, c2, w2))
        self.dec3 = nn.Sequential(_conv_relu_bn(c2 + c1, c1, w1), _conv_relu_bn(c1, c1, w1))
        self.output = nn.Conv2d(c1, 3, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.enc4(self.pool(e3))
        d1 = self.dec1(torch.cat([F.interpolate(b, scale_factor=2, mode="nearest"), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d1, scale_factor=2, mode="nearest"), e2], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d2, scale_factor=2, mode="nearest"), e1], dim=1))
        return self.output(d3)  # [B, 3, H, W] logits


class TrackNetV2Official(nn.Module):
    """官方 TrackNetV2（纯 U-Net，无 motion 融合）。

    与 TrackNetV4 共享同一 backbone（Conv→ReLU→BatchNorm2d），
    输出 3 通道 logits，交由下游统一 sigmoid。
    """

    def __init__(self, sequence_length: int = 3, input_channels: int = 9,
                 base_channels: int = 64, height: int = 288, width: int = 512):
        super().__init__()
        self.sequence_length = sequence_length
        self.backbone = OfficialBackbone(in_channels=input_channels, base=base_channels,
                                         height=height, width=width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)  # [B, 3, H, W] logits


class TrackNetV4(nn.Module):
    """官方 TrackNetV4：backbone 出 3 通道 logits → 输出层 motion 融合 → sigmoid。

    ``fusion_type`` 取 ``"TypeA"`` 或 ``"TypeB"``。
    """

    def __init__(self, sequence_length: int = 3, fusion_type: str = "TypeB",
                 input_channels: int = 9, base_channels: int = 64,
                 height: int = 288, width: int = 512,
                 norm_mean=None, norm_std=None):
        super().__init__()
        if fusion_type not in ("TypeA", "TypeB"):
            raise ValueError("fusion_type must be 'TypeA' or 'TypeB'")
        self.sequence_length = sequence_length
        self.fusion_type = fusion_type
        self.backbone = OfficialBackbone(in_channels=input_channels, base=base_channels,
                                         height=height, width=width)
        # norm_mean/norm_std：输入用的归一化（见 MotionPromptLayer），默认官方那套
        self.motion_prompt = MotionPromptLayer(mean=norm_mean, std=norm_std)

    def _frames_from_input(self, x: torch.Tensor) -> torch.Tensor:
        t = self.sequence_length
        return x[:, : t * 3].reshape(x.shape[0], t, 3, x.shape[-2], x.shape[-1])

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)  # [B, 3, H, W]
        att = self.motion_prompt(self._frames_from_input(x))  # [B, T-1, H, W]
        if self.fusion_type == "TypeA":
            out0 = logits[:, 0:1]
            out1 = logits[:, 1:2] * att[:, 0:1]
            out2 = logits[:, 2:3] * att[:, 1:2]
        else:  # TypeB
            out0 = logits[:, 0:1] * att[:, 0:1]
            out1 = logits[:, 1:2] * ((att[:, 0:1] + att[:, 1:2]) / 2.0)
            out2 = logits[:, 2:3] * att[:, 1:2]
        return torch.cat([out0, out1, out2], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))


__all__ = ["TrackNetV4", "TrackNetV2Official", "MotionPromptLayer", "OfficialBackbone",
           "OFFICIAL_MEAN", "OFFICIAL_STD"]
