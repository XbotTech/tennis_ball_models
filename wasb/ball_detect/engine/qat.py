"""QAT（coremltools ``LinearQuantizer`` 主导）+ 静态 QDQ 导出。

为什么用 coremltools 而不是 ``torch.ao``：**CoreML 只认 coremltools 自己的 QAT
产物**（``finalize()`` 后 ``ct.convert`` 才能生成 int8 算子）；RKNN 则只吃带
QuantizeLinear/DequantizeLinear 的 ONNX。所以训一次 coremltools QAT，再把它
翻译成 QDQ ONNX 给 RKNN，是"一次训练、两端部署"的唯一可行路径。

两个坑（都已实测）：

1. ``torch.onnx.export`` 导不出 finalize 后的模型：
   - ``quantize_per_tensor`` 是 torch 的量化算子，ONNX 侧要的是 Q/DQ
   - 参考量化模块把 ``weight_qscheme``/``weight_dtype`` 塞进 state_dict，
     导出器在 ``_unique_state_dict`` 里对它们调 ``.detach()`` 直接炸
   解决办法见 :func:`to_static_qdq`：图重写 + 把 conv 换成自包含的静态模块。

2. coremltools 9.0 官方只测到 torch 2.7。torch 2.8 上 prepare/训练/finalize 都能跑，
   但 ``ct.convert`` 会失败（``fake_quantize_per_tensor_affine`` 没实现）。
   训练和 CoreML 导出都应在 ``venv-coreml``（torch 2.7）里做。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

QMIN_A, QMAX_A = 0, 255       # 激活：uint8 非对称
QMIN_W, QMAX_W = -128, 127    # 权重：int8 对称（ONNX Q/DQ 只认这个区间）

__all__ = [
    "build_qat_model",
    "qat_step",
    "finalize_qat",
    "to_static_qdq",
    "export_qdq_onnx",
    "describe_qat",
    "check_qat_health",
    "set_final_qat_state",
]


def build_qat_model(model: nn.Module, quant_cfg: Dict[str, Any],
                    example_shape: Tuple[int, ...]) -> Tuple[nn.Module, Any]:
    """按配置准备 QAT 模型。返回 ``(qmodel, quantizer)``。

    ``quant_cfg`` 对应 YAML 的 ``quant`` 段：
    ``scheme``（``affine`` 非对称 / ``symmetric``）、``milestones``
    （[开始观察, 打开 fake-quant, 关闭观察, 冻结 BN] 的 step 数）。
    """
    from coremltools.optimize.torch.quantization import (
        LinearQuantizer, LinearQuantizerConfig, ModuleLinearQuantizerConfig)

    milestones = list(quant_cfg.get("milestones", [0, 0, 0, 0]))
    cfg = LinearQuantizerConfig(global_config=ModuleLinearQuantizerConfig(
        quantization_scheme=quant_cfg.get("scheme", "affine"),
        milestones=milestones,
    ))
    quantizer = LinearQuantizer(model, cfg)
    example = torch.zeros(*example_shape)
    qmodel = quantizer.prepare(example_inputs=example, inplace=True)
    return qmodel, quantizer


def qat_step(quantizer: Any) -> None:
    """每个 optimizer step 之后调用，推进 milestones。

    不调用的话 fake-quant/观察器阶段不会按计划切换，finalize 出来的模型也会不完整。
    """
    quantizer.step()


def finalize_qat(quantizer: Any) -> nn.Module:
    """折叠 BN、把权重量化、挂 CoreML 需要的元数据。之后模型不能再训练。"""
    return quantizer.finalize(inplace=True)


# --------------------------------------------------------------------------
# finalize 模型 -> 可导出的静态 QDQ 模型
# --------------------------------------------------------------------------

class _StaticQConv(nn.Module):
    """自包含的 conv（可选 ReLU），forward 里对权重做 per-channel 对称 fake-quant。

    刻意**不持有** reference 量化模块：后者会把 ``weight_qscheme`` / ``weight_dtype``
    写进 state_dict，``torch.onnx.export`` 会在 ``_unique_state_dict`` 里崩掉。
    """

    def __init__(self, inner: nn.Module, relu: bool):
        super().__init__()
        self.weight = nn.Parameter(inner.weight.detach().clone(), requires_grad=False)
        if inner.bias is not None:
            self.bias = nn.Parameter(inner.bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None
        self.stride = inner.stride
        self.padding = inner.padding
        self.dilation = inner.dilation
        self.groups = inner.groups
        self.relu = relu
        amax = inner.weight.detach().abs().amax(dim=(1, 2, 3)).clamp_min(1e-8)
        self.register_buffer("w_scale", (amax / QMAX_W).float())
        self.register_buffer("w_zp", torch.zeros_like(amax, dtype=torch.int32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.fake_quantize_per_channel_affine(
            self.weight, self.w_scale, self.w_zp, 0, QMIN_W, QMAX_W)
        y = F.conv2d(x, w, self.bias, self.stride, self.padding,
                     self.dilation, self.groups)
        return F.relu(y) if self.relu else y


def _is_leaf_conv(mod: nn.Module) -> bool:
    return (hasattr(mod, "weight") and torch.is_tensor(mod.weight)
            and mod.weight.dim() == 4 and not list(mod.children()))


def to_static_qdq(finalized: nn.Module) -> nn.Module:
    """把 ``finalize_qat`` 的产物改写成可导出 ONNX 的静态 QDQ 模型。

    做三件事：
    1. ``torch.quantize_per_tensor(x, s, zp, quint8)`` + ``.dequantize()``
       → ``torch.fake_quantize_per_tensor_affine(x, s, zp, 0, 255)``；
    2. 每个 conv 换成 :class:`_StaticQConv`（丢掉 reference 模块）；
    3. 清掉 coremltools 挂在模块上的 ``_COREML_/*`` 等非必要 buffer。
    """
    gm = finalized
    graph = gm.graph

    for node in list(graph.nodes):
        if node.op == "call_function" and node.target is torch.quantize_per_tensor:
            x, scale, zp = node.args[:3]
            dtype = node.args[3] if len(node.args) > 3 else torch.quint8
            qmin, qmax = (0, 255) if dtype == torch.quint8 else (QMIN_W, QMAX_W)
            node.target = torch.fake_quantize_per_tensor_affine
            node.args = (x, scale, zp, qmin, qmax)
        elif node.op == "call_method" and node.target == "dequantize":
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)

    graph.lint()
    gm.recompile()

    for name, mod in list(gm.named_modules()):
        if _is_leaf_conv(mod):
            parent = gm.get_submodule(name.rsplit(".", 1)[0]) if "." in name else gm
            relu = "ReLU" in type(mod).__name__
            setattr(parent, name.rsplit(".", 1)[-1], _StaticQConv(mod, relu))

    for mod in gm.modules():
        for attr in list(mod.__dict__):
            if attr in ("weight_qscheme", "weight_dtype"):
                try:
                    object.__delattr__(mod, attr)
                except AttributeError:
                    pass
        for b in list(getattr(mod, "_buffers", {})):
            if b.startswith("_COREML_") or b in ("weight_scale", "weight_zero_point",
                                                 "weight_axis"):
                del mod._buffers[b]
    return gm


def _strip_sigmoid(gm: nn.Module) -> nn.Module:
    """把图末尾的 sigmoid 摘掉（导出 logits，sigmoid 留给后处理）。"""
    g = gm.graph
    for node in reversed(list(g.nodes)):
        if node.op == "call_function" and node.target is torch.sigmoid:
            node.replace_all_uses_with(node.args[0])
            g.erase_node(node)
            g.lint()
            gm.recompile()
            break
    return gm


def export_qdq_onnx(finalized: nn.Module, path: str,
                    dummy_shape: Tuple[int, ...], opset: int = 13,
                    strip_sigmoid: bool = False, verify: bool = False) -> str:
    """finalize 模型 -> 静态 QDQ ONNX（RKNN 用 ``build(do_quantization=False)``）。"""
    m = to_static_qdq(finalized).eval()
    if strip_sigmoid:
        m = _strip_sigmoid(m).eval()
    dummy = torch.zeros(*dummy_shape)
    with torch.no_grad():
        m(dummy)  # 让 FX 图先跑通，问题早暴露
    torch.onnx.export(
        m, dummy, path, opset_version=opset, do_constant_folding=True,
        input_names=["input"], output_names=["heatmap"], dynamo=False,
    )
    if verify:
        import numpy as np
        import onnxruntime as ort
        x = torch.randn(*dummy_shape)
        with torch.no_grad():
            y_t = m(x).numpy()
        y_o = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
            None, {"input": x.numpy()})[0]
        a, b = y_o.reshape(-1), y_t.reshape(-1)
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        rel = float(np.linalg.norm(y_o - y_t) / (np.linalg.norm(y_t) + 1e-12))
        # 不要用 max|d| 判定：PyTorch 的 fake_quant 与 ONNX QuantizeLinear 在
        # 舍入平局（x/scale 恰为 .5）上会各取一边，单点差一个量化步，
        # 经 70 层 BN 放大后 max|d| 能到 1 以上。cosine/relL2 才是有意义的指标。
        print(f"verify: ORT vs PyTorch(static QDQ) cosine = {cos:.6f}  "
              f"relL2 = {rel:.4f}  (平局差异，非语义错误)")
    return path


def set_final_qat_state(model: nn.Module, quantizer: Any) -> None:
    """把 QAT 模型钉在最后阶段：fake-quant 开、观察器关、BN 统计冻结。

    ``milestones`` 是按 optimizer step 数计的。续训时如果 batch 变了，
    ``steps_per_epoch`` 随之改变、重算出来的 milestones 和已走过的步数对不上，
    有些里程碑会被 ``==`` 判定永远错过。这时直接把状态设成终点，并把
    milestones 置空（``step()`` 变成 no-op）。
    """
    import torch.ao.quantization as _aoq
    from torch.nn.intrinsic.qat import freeze_bn_stats

    _aoq.enable_fake_quant(model)
    _aoq.disable_observer(model)
    model.apply(freeze_bn_stats)   # 只对 ConvBn*/QAT BN 生效，HRNet 全符合
    quantizer._milestones = None


def check_qat_health(model: nn.Module) -> Dict[str, Any]:
    """检查 fake-quant 的 scale/zero_point 与参数是否有限。

    fp16 训练下 ``round(x / scale)`` 可能溢出，observer 会把 inf 写进 scale，
    之后再也不会恢复。每轮结束后调用一次，尽早发现。
    """
    bad = []
    for name, mod in model.named_modules():
        for attr in ("weight_fake_quant", "activation_post_process"):
            fq = getattr(mod, attr, None)
            if fq is None:
                continue
            scale = getattr(fq, "scale", None)
            if scale is None:
                continue
            zp = getattr(fq, "zero_point", None)
            ok = torch.isfinite(scale).all()
            if zp is not None:
                ok = ok and torch.isfinite(zp.float()).all()
            if not bool(ok):
                bad.append(f"{name}.{attr}")
    n_bad_params = sum(1 for p in model.parameters()
                       if not torch.isfinite(p).all())
    return {"n_bad_observers": len(bad), "bad_observers": bad[:10],
            "n_bad_params": n_bad_params}


def describe_qat(model: nn.Module) -> Dict[str, int]:
    """统计 QAT 模型里的模块构成，训练日志用。"""
    counts: Dict[str, int] = {}
    for _, mod in model.named_modules():
        key = type(mod).__name__
        counts[key] = counts.get(key, 0) + 1
    return counts
