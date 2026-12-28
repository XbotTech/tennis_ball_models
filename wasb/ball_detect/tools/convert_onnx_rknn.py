#!/usr/bin/env python3
"""ONNX -> RKNN。专为 QAT 的 QDQ 图设计：默认复用图里已有的量化参数。

**必须在 ``.venv-rknn`` 里运行**（rknn-toolkit2 只在 x86 Linux 上，且自带 torch）。
本脚本刻意不 import 项目里的任何训练代码。

两种模式：

* **QAT（推荐）**：输入带 Q/DQ 的 ONNX，``build(do_quantization=False)``
  直接复用训练得到的 scale，不做重新校准。
* **PTQ**：输入 float ONNX + ``--calib calib/dataset.txt``，
  ``build(do_quantization=True)`` 由 RKNN 自己校准。

用法::

    .venv-rknn/bin/python -m ball_detect.tools.convert_onnx_rknn \\
        --onnx runs/tennis/wasb_640_qat/export/wasb_qat_qdq.onnx \\
        --target rk3566 --output runs/tennis/wasb_640_qat/export/wasb.rknn

    # 顺便跑 x86 模拟器，和 onnxruntime 对比
    .venv-rknn/bin/python -m ball_detect.tools.convert_onnx_rknn --onnx ... --simulate
"""

from __future__ import annotations

import argparse
import time


def main() -> int:
    ap = argparse.ArgumentParser(description="ONNX -> RKNN（QAT QDQ / PTQ）")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--target", default="rk3566",
                    help="rk3562 / rk3566 / rk3568 / rk3576 / rk3588")
    ap.add_argument("--calib", default=None,
                    help="PTQ 校准集 dataset.txt；给了就走 do_quantization=True")
    ap.add_argument("--opt-level", type=int, default=2,
                    help="QAT 模型建议 2（3 会做算子融合，RKNN 官方提示可能造成 QAT 漂移）")
    ap.add_argument("--simulate", action="store_true",
                    help="在 x86 模拟器上跑一次，和 onnxruntime 比 cosine")
    args = ap.parse_args()

    from rknn.api import RKNN
    import onnx

    # 输入通道数从 ONNX 读（3 帧=9 通道，9 帧=27 通道），不要写死
    _m = onnx.load(args.onnx)
    _dims = [d.dim_value for d in _m.graph.input[0].type.tensor_type.shape.dim]
    n_ch = _dims[1] if len(_dims) > 1 and _dims[1] > 0 else 9
    print(f"input shape {_dims} | channels {n_ch}")

    do_quant = args.calib is not None
    rknn = RKNN(verbose=False)
    ret = rknn.config(
        target_platform=args.target,
        mean_values=[[0.0] * n_ch],   # 归一化在 QDQ 图之外完成
        std_values=[[1.0] * n_ch],
        quantized_dtype="asymmetric_quantized-8",
        quantized_method="channel",
        optimization_level=args.opt_level,
    )
    print(f"config({args.target}, opt={args.opt_level}): {ret}")

    t0 = time.time()
    ret = rknn.load_onnx(model=args.onnx)
    print(f"load_onnx: {ret}  ({time.time() - t0:.1f}s)")
    if ret != 0:
        raise SystemExit("load_onnx failed")

    t0 = time.time()
    if do_quant:
        ret = rknn.build(do_quantization=True, dataset=args.calib)
    else:
        ret = rknn.build(do_quantization=False)
    print(f"build(do_quantization={do_quant}): {ret}  ({time.time() - t0:.1f}s)")
    if ret != 0:
        raise SystemExit("build failed")

    ret = rknn.export_rknn(args.output)
    print(f"export_rknn: {ret} -> {args.output}")
    if ret != 0:
        raise SystemExit("export_rknn failed")

    if args.simulate:
        import numpy as np
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None
        ret = rknn.init_runtime()
        print("init_runtime (simulator):", ret)
        shape = [d if d > 0 else 1 for d in _dims]
        x = np.random.randn(*shape).astype(np.float32)
        y = np.asarray(rknn.inference(inputs=[x], data_format="nchw")[0])
        if ort is not None:
            ref = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
            y_ref = ref.run(None, {"input": x})[0]
            a, b = y.reshape(-1), y_ref.reshape(-1)
            cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            print(f"simulator: out {y.shape} | cos(rknn, onnx) = {cos:.6f}")
        else:
            print(f"simulator: out {y.shape}（未装 onnxruntime，跳过对比）")

    rknn.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
