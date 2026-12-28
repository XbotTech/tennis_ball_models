#!/usr/bin/env python3
"""把 WASB 的 QAT checkpoint 导成**静态 QDQ ONNX**。

这是 QAT 的部署产物：图里带 QuantizeLinear/DequantizeLinear，量化参数
来自训练时学到的 scale（不是重新校准的）。

用法::

    python -m ball_detect.tools.export_wasb_qat_onnx \\
        --weights runs/tennis/wasb_640_qat/best_f1.pt \\
        --output runs/tennis/wasb_640_qat/export/wasb_qat_qdq.onnx

下游：

* **RKNN**（已确认可用）::

      .venv-rknn/bin/python -m ball_detect.tools.convert_onnx_rknn \\
          --onnx wasb_qat_qdq.onnx --target rk3566 --output wasb.rknn

* **CoreML**：取决于你们的 ONNX→CoreML 转换器认不认 Q/DQ；不认的话
  按 ``cto.linear_quantize_*`` 另走一条 PTQ 路径。

注意模型输出是 **logits**：checkpoint 里的 QAT 模型带 sigmoid（训练用），
导出时会去掉，sigmoid 交给后处理（见 ``models/deploy.py``）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.deploy import HRNetDeploy


def main() -> int:
    ap = argparse.ArgumentParser(description="QAT checkpoint -> 静态 QDQ ONNX")
    ap.add_argument("--weights", required=True, help="QAT 训练产出的 .pt")
    ap.add_argument("--output", required=True, help="输出 .onnx")
    ap.add_argument("--key", default="model", help="checkpoint 里取哪份权重")
    ap.add_argument("--opset", type=int, default=13, help="QDQ 需要 >=13")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--sigmoid", action="store_true",
                    help="保留 sigmoid（默认去掉，输出 logits）")
    ap.add_argument("--verify", action="store_true",
                    help="用 onnxruntime 与 PyTorch 静态 QDQ 图对比")
    args = ap.parse_args()

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    q = ckpt.get("quant")
    if not q:
        raise SystemExit(f"{args.weights} 不是 QAT checkpoint（缺少 quant 键）")
    sd = ckpt.get(args.key)
    if sd is None:
        raise SystemExit(f"{args.weights} 里没有 {args.key!r}（可选：{list(ckpt)}）")

    frames_in = int(q.get("frames_in", 3))
    frames_out = int(q.get("frames_out", 3))
    height = int(q.get("height", 360))
    width = int(q.get("width", 640))
    shape = (args.batch, 3 * frames_in, height, width)

    from ball_detect.engine.qat import build_qat_model, export_qdq_onnx, finalize_qat

    hrnet = HRNet(frames_in=frames_in, frames_out=frames_out)
    deploy = HRNetDeploy(hrnet, sigmoid=True)
    qcfg = {"scheme": q.get("scheme", "affine"),
            "milestones": q.get("milestones", [-1, -1, -1, -1])}
    model, quantizer = build_qat_model(deploy, qcfg, shape)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"QAT 权重不匹配: missing={missing} unexpected={unexpected}")

    finalized = finalize_qat(quantizer)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    export_qdq_onnx(finalized, str(out), shape, opset=args.opset,
                    strip_sigmoid=not args.sigmoid, verify=args.verify)

    blob = out.read_bytes()
    print(f"exported: {out}  {len(blob) / 1024 / 1024:.1f} MB | "
          f"input {shape} | sigmoid={args.sigmoid} | opset={args.opset}")
    print(f"  (epoch={ckpt.get('epoch')}, "
          f"val_f1={(ckpt.get('val_metrics') or {}).get('f1')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
