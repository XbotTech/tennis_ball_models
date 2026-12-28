#!/usr/bin/env python3
"""消融：QAT 的 observer scales + base fp32 权重 -> QDQ ONNX。

目的：把 QAT 的量化 scale 和 QAT 权重微调分开。和 PTQ（base 权重 + PTQ 校准 scale）
对比，若本模型也明显低于 PTQ，则问题在 QAT scale；若接近 PTQ，则问题在 QAT 权重。
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import re
import torch

from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.deploy import HRNetDeploy
from ball_detect.engine.qat import build_qat_model, finalize_qat, export_qdq_onnx


def map_base_key(k):
    """QAT prepare 把 conv+BN 融合成 ConvBn2d，需要把 base 的独立 BN 键映射过去。"""
    k = k.replace("hrnet.bn1.", "hrnet.conv1.bn.").replace("hrnet.bn2.", "hrnet.conv2.bn.")
    k = re.sub(r"(hrnet\.layer\d+\.\d+)\.bn1\.", r"\1.conv1.bn.", k)
    k = re.sub(r"(hrnet\.layer\d+\.\d+)\.bn2\.", r"\1.conv2.bn.", k)
    k = re.sub(r"(hrnet\.layer\d+\.\d+\.downsample)\.1\.", r"\1.0.bn.", k)
    k = re.sub(r"(hrnet\.transition\d+\.\d+)\.1\.", r"\1.0.bn.", k)
    k = re.sub(r"(hrnet\.stage\d+\.\d+\.branches\.\d+\.\d+)\.bn1\.", r"\1.conv1.bn.", k)
    k = re.sub(r"(hrnet\.stage\d+\.\d+\.branches\.\d+\.\d+)\.bn2\.", r"\1.conv2.bn.", k)
    k = re.sub(r"(hrnet\.stage\d+\.\d+\.branches\.\d+\.\d+\.downsample)\.1\.", r"\1.0.bn.", k)
    k = re.sub(r"(hrnet\.layer\d+\.\d+)\.bn3\.", r"\1.conv3.bn.", k)
    k = re.sub(r"(hrnet\.stage\d+\.\d+\.branches\.\d+\.\d+)\.bn3\.", r"\1.conv3.bn.", k)
    k = re.sub(r"(hrnet\.transition\d+\.\d+\.\d+)\.1\.", r"\1.0.bn.", k)
    k = re.sub(r"(hrnet\.stage\d+\.\d+\.fuse_layers\.\d+\.\d+)\.1\.", r"\1.0.bn.", k)
    k = re.sub(r"(hrnet\.stage\d+\.\d+\.fuse_layers\.\d+\.\d+\.\d+)\.1\.", r"\1.0.bn.", k)
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qat", required=True, help="QAT v2 best_f1.pt")
    ap.add_argument("--base", required=True, help="base fp32 best_f1.pt")
    ap.add_argument("--base-key", default="model_ema")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ck_q = torch.load(args.qat, map_location="cpu", weights_only=False)
    q = ck_q.get("quant") or {}
    sd_q = ck_q.get("model")
    if not q or sd_q is None:
        raise SystemExit("QAT checkpoint missing quant/model")
    ck_b = torch.load(args.base, map_location="cpu", weights_only=False)
    sd_b = ck_b.get(args.base_key)
    if sd_b is None:
        raise SystemExit("base checkpoint missing key %s" % args.base_key)

    fi = int(q.get("frames_in", 3))
    fo = int(q.get("frames_out", 3))
    h = int(q.get("height", 360))
    w = int(q.get("width", 640))
    shape = (1, 3 * fi, h, w)

    hrnet = HRNet(frames_in=fi, frames_out=fo)
    deploy = HRNetDeploy(hrnet, sigmoid=True)
    qcfg = {"scheme": q.get("scheme", "affine"),
            "milestones": q.get("milestones", [-1, -1, -1, -1])}
    model, quantizer = build_qat_model(deploy, qcfg, shape)
    miss_q, unexp_q = model.load_state_dict(sd_q, strict=False)
    print("QAT load: missing=%d unexpected=%d" % (len(miss_q), len(unexp_q)), flush=True)

    # 关键：加载 base 权重/BN，覆盖 QAT 微调后的权重；observer scales 保留
    mapped = {map_base_key(k): v for k, v in sd_b.items()}
    miss_b, unexp_b = model.load_state_dict(mapped, strict=False)
    print("base load: missing=%d unexpected=%d" % (len(miss_b), len(unexp_b)), flush=True)
    print("  missing sample:", list(miss_b)[:6], flush=True)
    print("  unexpected sample:", list(unexp_b)[:6], flush=True)

    finalized = finalize_qat(quantizer)
    export_qdq_onnx(finalized, args.output, shape, opset=13,
                    strip_sigmoid=True, verify=False)
    print("exported:", args.output, "shape", shape, flush=True)


if __name__ == "__main__":
    main()
