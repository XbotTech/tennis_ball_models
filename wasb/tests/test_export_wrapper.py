"""导出包装的契约回归：``HRNetDeploy`` 必须与训练/评测侧的 ``WasbWrapper`` 等价。

锁定两件事：
1. ``sigmoid(HRNetDeploy(x))`` 与 ``WasbWrapper(x)`` 数值一致（默认导出契约）；
2. ``out_index=1`` 只切中间帧，且等于完整输出的第 1 通道。

跑法（二选一）::

    PYTHONPATH=. .venv/bin/python tests/test_export_wrapper.py
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_export_wrapper.py -v
"""
from __future__ import annotations

import torch

from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.deploy import HRNetDeploy, HRNetSigmoid


class WasbWrapper(torch.nn.Module):
    """与 ``train_wasb.WasbWrapper`` 相同（避免 import 训练脚本拖进一堆依赖）。"""

    def __init__(self, hrnet):
        super().__init__()
        self.hrnet = hrnet

    def forward(self, x):
        return torch.sigmoid(self.hrnet(x)[0])


def _build():
    torch.manual_seed(0)
    hrnet = HRNet(frames_in=3, frames_out=3).eval()
    return hrnet


def test_sigmoid_wrapper_matches_wasb_wrapper():
    hrnet = _build()
    x = torch.randn(1, 9, 64, 80)
    with torch.no_grad():
        ref = WasbWrapper(hrnet)(x)
        got = HRNetSigmoid(hrnet)(x)
    assert got.shape == ref.shape == (1, 3, 64, 80)
    assert torch.allclose(got, ref, atol=1e-6), (got - ref).abs().max()


def test_logits_wrapper_equals_sigmoid_of_logits():
    hrnet = _build()
    x = torch.randn(1, 9, 64, 80)
    with torch.no_grad():
        logits = HRNetDeploy(hrnet, sigmoid=False)(x)
        prob = HRNetDeploy(hrnet, sigmoid=True)(x)
    assert torch.equal(prob, torch.sigmoid(logits))


def test_out_index_slices_middle_frame():
    hrnet = _build()
    x = torch.randn(1, 9, 64, 80)
    with torch.no_grad():
        full = HRNetDeploy(hrnet, out_index=None)(x)
        mid = HRNetDeploy(hrnet, out_index=1)(x)
    assert mid.shape == (1, 1, 64, 80)
    assert torch.equal(mid, full[:, 1:2])


if __name__ == "__main__":
    test_sigmoid_wrapper_matches_wasb_wrapper()
    test_logits_wrapper_equals_sigmoid_of_logits()
    test_out_index_slices_middle_frame()
    print("ok")
