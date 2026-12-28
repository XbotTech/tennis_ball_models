#!/usr/bin/env python3
"""把 WASB HRNet checkpoint 导出为 ONNX（含 sigmoid，接口与 ai_coach_infer 一致）。

接口契约（与 ai_coach_infer/models/onnx/wasb_tennis_detector.onnx 相同）::

    input   input    [1, 9, 288, 512]  float32  RGB + ImageNet 归一化
    output  heatmap  [1, 3, 288, 512]  float32  3 张 sigmoid 热图（概率）

与 ai_coach_infer 自带的 ``export_onnx_wasb.py`` 的区别：本脚本**默认取
``model_ema``**（评测/部署口径），而不是 ``model``（训练侧权重）；这对
v5/v7/v8/v9 这种带 EMA 的微调 run 很重要。

用法::

    python -m ball_detect.tools.export_wasb_onnx \
        --weights runs/tennis/wasb_finetune_v9_sigma2p5/best_f1.pt \
        --output runs/tennis/wasb_finetune_v9_sigma2p5/export/v9_best_ema.onnx \
        --verify
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ball_detect.models.deploy import HRNetDeploy, HRNetSigmoid, load_hrnet_for_deploy


def main() -> int:
    ap = argparse.ArgumentParser(description="导出 WASB HRNet 到 ONNX")
    ap.add_argument("--weights", required=True, help="checkpoint (.pt)")
    ap.add_argument("--output", required=True, help="输出 .onnx")
    ap.add_argument("--key", default="model_ema",
                    choices=["model_ema", "model", "model_state_dict"],
                    help="取哪份权重（默认 model_ema，与评测一致）")
    ap.add_argument("--frames-in", type=int, default=None)
    ap.add_argument("--frames-out", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--device", default="cpu")
    # ---- 部署契约 ----
    ap.add_argument("--no-sigmoid", action="store_true",
                    help="输出 logits 而不是 sigmoid 概率（量化导出用这个）")
    ap.add_argument("--out-index", type=int, default=None,
                    help="只输出指定输出通道（线上 protocol=center 用 1）")
    ap.add_argument("--batch", type=int, default=1, help="导出的静态 batch（默认 1）")
    ap.add_argument("--dynamic-batch", action="store_true",
                    help="沿用旧行为：batch 维设为动态")
    ap.add_argument("--verify", action="store_true", help="用 onnxruntime 对比 PyTorch 输出")
    args = ap.parse_args()

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    hrnet = load_hrnet_for_deploy(args.weights, key=args.key, device=args.device,
                                  frames_in=args.frames_in, frames_out=args.frames_out)
    geometry = ckpt.get("geometry") or {}
    args.height = args.height or geometry.get("height", 288)
    args.width = args.width or geometry.get("width", 512)
    args.frames_in = hrnet._frames_in
    if args.out_index is not None and not 0 <= args.out_index < hrnet._frames_out:
        ap.error("out-index outside model outputs")
    model = HRNetDeploy(hrnet, out_index=args.out_index, sigmoid=not args.no_sigmoid)
    model = model.to(args.device).eval()

    dummy = torch.randn(args.batch, 3 * args.frames_in, args.height, args.width,
                        device=args.device)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_axes = ({"input": {0: "batch"}, "heatmap": {0: "batch"}}
                    if args.dynamic_batch else None)
    torch.onnx.export(
        model, dummy, str(out_path),
        export_params=True, opset_version=args.opset, do_constant_folding=True,
        input_names=["input"], output_names=["heatmap"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    print(f"exported: {out_path}  (key={args.key}, epoch={ckpt.get('epoch')}, "
          f"sigmoid={not args.no_sigmoid}, out_index={args.out_index}, "
          f"batch={'dynamic' if args.dynamic_batch else args.batch})")

    if args.verify:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(out_path), sess_options=options, providers=["CPUExecutionProvider"])
        x = np.random.randn(args.batch, 3 * args.frames_in, args.height,
                            args.width).astype(np.float32)
        y_onnx = sess.run(None, {"input": x})[0]
        with torch.no_grad():
            y_torch = model(torch.from_numpy(x).to(args.device)).cpu().numpy()
        if y_onnx.shape != y_torch.shape or not (np.isfinite(y_onnx).all() and np.isfinite(y_torch).all()):
            raise RuntimeError("Invalid ONNX output shape or non-finite predictions")
        diff = float(np.abs(y_onnx - y_torch).max())
        print(f"verify: max|onnx-torch| = {diff:.7f}  (shape {y_onnx.shape})")
        if diff > 1e-4:
            print("[WARN] ONNX 与 PyTorch 输出差异偏大")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
