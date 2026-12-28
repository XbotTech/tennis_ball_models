"""轨迹修正网络（参考 TrackNetV3 的 InpaintNet）。

输入一段坐标序列 + mask，输出同一段修正后的坐标。只用于**后处理**：
WASB 检测器不变，rectifier 单独训练；推理时只替换 mask=1 的帧。

与 TrackNetV3 InpaintNet 的差异：
- 坐标仍用 [0,1] 归一化，便于跨分辨率复用；
- 可选输入通道（默认 3 = x, y, mask），后续可加 confidence/residual；
- 不内置 visibility head；mask 帧是否可见由调用方决定。
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    """残差+LayerNorm 的双层膨胀卷积块（TCN 变体用）。

    ``causal=False`` 时用 same padding，保持序列长度不变。
    """

    def __init__(self, channels: int, kernel: int = 3, dilation: int = 1,
                 dropout: float = 0.1, causal: bool = False):
        super().__init__()
        self.causal = bool(causal)
        if self.causal:
            self.pad1 = (kernel - 1) * dilation
            self.pad2 = (kernel - 1) * dilation
            conv_pad = 0
        else:
            pad = dilation * (kernel // 2)
            self.pad1 = self.pad2 = 0
            conv_pad = pad
        self.conv1 = nn.Conv1d(channels, channels, kernel,
                               padding=conv_pad, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel,
                               padding=conv_pad, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _norm(x, norm):
        return norm(x.transpose(1, 2)).transpose(1, 2)

    @staticmethod
    def _pad(x, pad):
        return F.pad(x, (pad, 0)) if pad > 0 else x

    def forward(self, x):
        y = F.gelu(self.conv1(self._pad(x, self.pad1)))
        y = self.drop(self._norm(y, self.norm1))
        y = self.conv2(self._pad(y, self.pad2))
        y = self._norm(y, self.norm2)
        return F.gelu(x + self.drop(y))


class Conv1DBlock(nn.Module):
    """Conv1d(k=3, same) + LeakyReLU（与 TrackNetV3 一致，无 BN）。

    dilation > 1 时用 padding=dilation 保持 L 不变，感受野变为 2*dilation+1。
    """

    def __init__(self, in_dim: int, out_dim: int, dilation: int = 1):
        super().__init__()
        self.dilation = int(dilation)
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=3,
                              padding=self.dilation, dilation=self.dilation,
                              bias=True)
        self.act = nn.LeakyReLU(0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class Double1DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int,
                 dilation_1: int = 1, dilation_2: int = 1):
        super().__init__()
        self.conv_1 = Conv1DBlock(in_dim, out_dim, dilation=dilation_1)
        self.conv_2 = Conv1DBlock(out_dim, out_dim, dilation=dilation_2)

    def forward(self, x):
        return self.conv_2(self.conv_1(x))


class RectifierNet(nn.Module):
    """1D temporal U-Net。

    Args:
        in_dim: 3 = (x, y, mask)，可扩展为 4/5（额外 confidence/residual）
        width: 第一层通道数，默认 32（与 TrackNetV3 相同）
        dilated: True 时把 9 个卷积换成膨胀卷积，感受野 19 -> 79 帧
    """

    def __init__(self, in_dim: int = 3, width: int = 32, out_dim: int = 2,
                 dilated: bool = False):
        super().__init__()
        w = int(width)
        self.in_dim = int(in_dim)
        self.width = w
        self.dilated = bool(dilated)
        if self.dilated:
            # RF = 1 + 2*(1+2+4+8+16+4+2+1+1) = 79 帧
            d = (1, 2, 4, 8, 16, 4, 2, 1)
        else:
            d = (1, 1, 1, 1, 1, 1, 1, 1)
        self.down_1 = Conv1DBlock(in_dim, w, dilation=d[0])
        self.down_2 = Conv1DBlock(w, w * 2, dilation=d[1])
        self.down_3 = Conv1DBlock(w * 2, w * 4, dilation=d[2])
        self.bottleneck = Double1DConv(w * 4, w * 8,
                                       dilation_1=d[3], dilation_2=d[4])
        self.up_1 = Conv1DBlock(w * 8 + w * 4, w * 4, dilation=d[5])
        self.up_2 = Conv1DBlock(w * 4 + w * 2, w * 2, dilation=d[6])
        self.up_3 = Conv1DBlock(w * 2 + w, w, dilation=d[7])
        self.predictor = nn.Conv1d(w, out_dim, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, coords: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: [B, L, 2] 归一化坐标；mask 位置应已置 0
            mask:   [B, L, 1] 1 = 需要重算
        Returns:
            [B, L, 2] 修正后的归一化坐标
        """
        x = self._encode(coords, mask)
        return self.sigmoid(self.predictor(x)).permute(0, 2, 1)

    def encode_features(self, feats: torch.Tensor) -> torch.Tensor:
        """输入已经是 [B,L,in_dim]，返回 U-Net 最后一层特征 [B,width,L]。"""
        x = feats.permute(0, 2, 1)                 # [B,in_dim,L]
        x1 = self.down_1(x)
        x2 = self.down_2(x1)
        x3 = self.down_3(x2)
        x = self.bottleneck(x3)
        x = torch.cat([x, x3], dim=1)
        x = self.up_1(x)
        x = torch.cat([x, x2], dim=1)
        x = self.up_2(x)
        x = torch.cat([x, x1], dim=1)
        return self.up_3(x)

    def _encode(self, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([coords, mask], dim=-1)      # [B,L,in_dim]
        return self.encode_features(x)


class LinearResidualRectifier(nn.Module):
    """复用 RectifierNet 的 U-Net 编码器，输出改成 linear_base + residual。

    输入 feats 的通道顺序（7 通道）::

        0-1: coords - base（mask 帧为 0）
        2  : mask
        3-4: base - c
        5  : 相对窗口中心的时间
        6  : gap 长度 / L

    前 3 通道对齐预训练 rectifier 的 (x, y, mask)，方便从 3 通道 checkpoint
    扩到 7 通道；残差头 zero-init，初始输出严格等于线性插值。
    """

    def __init__(self, pretrained: str | None = None, in_dim: int = 7,
                 width: int = 32, dilated: bool = False):
        super().__init__()
        self.net = RectifierNet(in_dim=in_dim, width=width, dilated=dilated)
        self.res_head = nn.Conv1d(width, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)
        if pretrained:
            self.load_pretrained(pretrained)

    def load_pretrained(self, path: str):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("model") or {}
        new_state = {}
        for key, val in state.items():
            if key == "down_1.conv.weight":
                # 旧 [w,3,3] -> 新 [w,in_dim,3]，前 3 通道保留
                w_new = torch.zeros(val.shape[0], self.net.in_dim, val.shape[2])
                w_new[:, :val.shape[1]] = val
                new_state[key] = w_new
            elif key.startswith("predictor.") or key.startswith("sigmoid."):
                continue
            else:
                new_state[key] = val
        missing, unexpected = self.net.load_state_dict(new_state, strict=False)
        print(f"[linear-rectifier] loaded {path}; "
              f"missing={missing} unexpected={unexpected}", flush=True)

    def forward(self, feats: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """feats [B,L,in_dim], base [B,L,2] -> [B,L,2] = base + residual。"""
        h = self.net.encode_features(feats)
        res = self.res_head(h).permute(0, 2, 1)
        return base + res


class RectifierTCN(nn.Module):
    """非因果（双向上下文）膨胀 TCN，直接回归每帧坐标。

    复用本模块的 TemporalBlock（残差 + LayerNorm + 膨胀卷积）。
    dilations=(1,2,4,8) 时，4 个 block 各 2 层 conv，RF = 1+4*(1+2+4+8) = 61 帧。
    """

    def __init__(self, in_dim: int = 3, out_dim: int = 2, channels: int = 64,
                 dilations=(1, 2, 4, 8), dropout: float = 0.1):
        super().__init__()
        self.in_dim = int(in_dim)
        self.stem = nn.Conv1d(in_dim, channels, kernel_size=1)
        self.blocks = nn.ModuleList([
            TemporalBlock(channels, 3, int(d), dropout, causal=False)
            for d in dilations])
        self.head = nn.Conv1d(channels, out_dim, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([coords, mask], dim=-1).permute(0, 2, 1)
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.sigmoid(self.head(h)).permute(0, 2, 1)


class RectifierLSTM(nn.Module):
    """双向 LSTM：输入 [B,L,3]，输出 [B,L,2]。"""

    def __init__(self, in_dim: int = 3, out_dim: int = 2, hidden: int = 64,
                 layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.in_dim = int(in_dim)
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=int(layers),
                            batch_first=True, bidirectional=True,
                            dropout=float(dropout) if layers > 1 else 0.0)
        self.head = nn.Linear(hidden * 2, out_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([coords, mask], dim=-1)
        h, _ = self.lstm(x)
        return self.sigmoid(self.head(h))


def build_rectifier(backbone: str = "unet", in_dim: int = 3, out_dim: int = 2,
                    width: int = 32, dilated: bool = False, channels: int = 64,
                    dilations=(1, 2, 4, 8), hidden: int = 64, layers: int = 2,
                    dropout: float = 0.1) -> nn.Module:
    backbone = str(backbone).lower()
    if backbone == "tcn":
        return RectifierTCN(in_dim, out_dim, channels, dilations, dropout)
    if backbone == "lstm":
        return RectifierLSTM(in_dim, out_dim, hidden, layers, dropout)
    return RectifierNet(in_dim, width, out_dim, dilated)


def load_rectifier(path: str, device: str = "cpu"):
    """加载 checkpoint，返回 (model, config)。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    model = build_rectifier(
        backbone=str(cfg.get("backbone", "unet")),
        in_dim=int(cfg.get("in_dim", 3)),
        width=int(cfg.get("width", 32)),
        dilated=bool(cfg.get("dilated", False)),
        channels=int(cfg.get("channels", 64)),
        dilations=tuple(cfg.get("dilations", (1, 2, 4, 8))),
        hidden=int(cfg.get("hidden", 64)),
        layers=int(cfg.get("layers", 2)),
        dropout=float(cfg.get("dropout", 0.1))).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, cfg


def _window_starts(n: int, seq_len: int, step: int) -> List[int]:
    if n <= seq_len:
        return [0]
    starts = list(range(0, n - seq_len + 1, max(1, step)))
    if starts[-1] != n - seq_len:
        starts.append(n - seq_len)
    return starts


def _apply_taper(out, preds, mask):
    """把每个连续洞的补点向两侧可见点做 taper，消除接缝跳变。

    base = 洞两侧最近可见点的线性插值；
    out[t] = base[t] + w(t) * (rect[t] - base[t])
    w 在洞两端为 0，中间为 1（sin 窗）。
    """
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        lo, hi, L = i, j, j - i
        left = lo - 1
        while left >= 0 and preds[left] is None:
            left -= 1
        right = hi
        while right < n and preds[right] is None:
            right += 1
        if left >= 0 and right < n and L > 0:
            for k, t in enumerate(range(lo, hi)):
                w = math.sin(math.pi * k / (L - 1)) if L > 1 else 0.0
                a = (t - left) / max(1, right - left)
                bx = preds[left][0] * (1 - a) + preds[right][0] * a
                by = preds[left][1] * (1 - a) + preds[right][1] * a
                q = out[t]
                if q is None:
                    out[t] = (bx, by)
                else:
                    out[t] = (bx + w * (q[0] - bx), by + w * (q[1] - by))
        i = j
    return out


@torch.no_grad()
def rectify_sequence(model: RectifierNet,
                     preds: Sequence[Optional[Tuple[float, float]]],
                     mask: Sequence[bool],
                     width: float,
                     height: float,
                     seq_len: int = 16,
                     device: str = "cpu",
                     step: int = 1,
                     taper: bool = False) -> List[Optional[Tuple[float, float]]]:
    """对一条完整轨迹做滑窗修正，只改写 mask=True 的帧。

    preds: 原图像素坐标；None 表示该帧无检测
    mask:  需要修正的帧（空洞/飞点）
    返回：修正后的 preds（mask=False 的帧原样保留）
    """
    n = len(preds)
    if n == 0:
        return []
    out: List[Optional[Tuple[float, float]]] = list(preds)
    mask = [bool(m) for m in mask]
    if not any(mask):
        return out

    # 归一化输入；mask 帧坐标置 0（与训练一致）
    arr = torch.zeros(n, 2, dtype=torch.float32)
    for i, p in enumerate(preds):
        if p is not None and not mask[i]:
            arr[i, 0] = float(p[0]) / max(width, 1.0)
            arr[i, 1] = float(p[1]) / max(height, 1.0)
    m = torch.tensor(mask, dtype=torch.float32).unsqueeze(-1)  # [n,1]

    # 序列短于窗口时，尾部复制补齐（mask=0，不参与输出替换）
    pad = 0
    if n < seq_len:
        pad = seq_len - n
        arr = torch.cat([arr, arr[-1:].repeat(pad, 1)], dim=0)
        m = torch.cat([m, torch.zeros(pad, 1)], dim=0)

    acc = torch.zeros(n, 2, dtype=torch.float32)
    cnt = torch.zeros(n, dtype=torch.float32)
    starts = _window_starts(arr.shape[0], seq_len, step)
    for s in starts:
        c = arr[s:s + seq_len].unsqueeze(0).to(device)
        mm = m[s:s + seq_len].unsqueeze(0).to(device)
        y = model(c, mm)[0].cpu()
        for k in range(seq_len):
            t = s + k
            if t >= n or not mask[t]:
                continue
            acc[t] += y[k]
            cnt[t] += 1.0

    for t in range(n):
        if mask[t] and cnt[t] > 0:
            xy = acc[t] / cnt[t]
            out[t] = (float(xy[0]) * width, float(xy[1]) * height)
    if taper:
        out = _apply_taper(out, preds, mask)
    return out
