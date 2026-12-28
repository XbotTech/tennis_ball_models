"""端侧部署用的 HRNet 导出包装。

训练/评测侧用的是 ``train_wasb.WasbWrapper``（sigmoid + dict 取值）。部署侧单独抽出来，
因为量化导出对输出契约有额外要求：

* **默认输出 logits，不含 sigmoid。** 热图极稀疏、概率集中在 0 附近，int8 会把码点
  浪费在 [0, 0.1]；RKNN 还常把 sigmoid 留在 fp16，在 3×H×W 的输出上形成 fp16 孤岛。
  sigmoid 交给后处理（与 ``engine/infer_heatmap.py``、``evaluation/heatmap_eval.py``
  现有做法一致）。
* **可选只输出中间帧。** 线上 ``protocol=center`` 只用 ``hms[1]``
  （见 ``infer_heatmap.py``），导出单通道能把输出张量从 3×H×W 降到 1×H×W。
* **固定 batch。** 端侧 batch 恒为 1，导出成静态 batch 可以让图更简单。

注意：``HRNet`` 的 ``forward`` 返回 ``{0: logits}``，这里只取 scale 0。
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["HRNetDeploy", "HRNetSigmoid", "load_hrnet_for_deploy"]


class HRNetDeploy(nn.Module):
    """``HRNet`` -> 张量 logits。

    Args:
        hrnet: 已构建好的 ``HRNet``（参数由调用方加载）。
        out_index: ``None`` 输出全部 ``frames_out`` 个通道；整数则只输出该通道。
        sigmoid: 是否在输出端套 sigmoid（仅为兼容旧 ONNX 契约）。
    """

    def __init__(self, hrnet: nn.Module, out_index: int | None = None,
                 sigmoid: bool = False):
        super().__init__()
        self.hrnet = hrnet
        self.out_index = out_index
        self.sigmoid = bool(sigmoid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.hrnet(x)
        if isinstance(y, dict):
            y = y[0]
        if self.out_index is not None:
            y = y[:, self.out_index:self.out_index + 1]
        if self.sigmoid:
            y = torch.sigmoid(y)
        return y


class HRNetSigmoid(HRNetDeploy):
    """旧契约：输出 ``[B, frames_out, H, W]`` sigmoid 概率。"""

    def __init__(self, hrnet: nn.Module):
        super().__init__(hrnet, out_index=None, sigmoid=True)


def load_hrnet_for_deploy(weights: str, key: str = "model_ema", device: str = "cpu",
                          frames_in: int | None = None, frames_out: int | None = None) -> nn.Module:
    """从 checkpoint 构建并加载 ``HRNet``（去掉 ``hrnet.`` 前缀）。

    取舍口径与评测一致：默认 ``model_ema``。
    """
    from ball_detect.models.wasb_checkpoint import from_state
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    if key not in ckpt or ckpt[key] is None:
        raise ValueError(f"Missing weights {key!r} in {weights}")
    return from_state(ckpt[key], frames_in=frames_in, frames_out=frames_out).to(device).eval()
