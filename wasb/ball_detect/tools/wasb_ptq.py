"""Manually export one WASB EMA checkpoint to a checked ONNX graph and INT8 RKNN."""
import argparse
import hashlib
import json
from io import BytesIO
import shutil
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from ball_detect.datasets.wasb import WasbDataset, find_clips
from ball_detect.models.deploy import HRNetDeploy
from ball_detect.models.wasb_checkpoint import from_state
from ball_detect.models.wasb_rknn import optimize, pack, MOTION_SCALE

ROOT = Path(__file__).resolve().parents[2]


def checkpoint(source):
    if source.is_dir():
        source = source / "best_nonoverlap_r4.pt"
    if not source.is_file():
        raise FileNotFoundError(f"{source} unavailable. Pass an explicit .pt for a historical model.")
    return source.resolve()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration(args, cfg, n, h, w, norm, halfpixel):
    if args.calib:
        paths = [args.calib.parent / p.strip() for p in args.calib.read_text().splitlines() if p.strip()]
        if not paths:
            raise ValueError("Empty calibration list")
        for path in paths:
            yield str(path), torch.from_numpy(np.load(path, allow_pickle=False))
        return
    roots = cfg.get("data", {}).get("trainset", [])
    if not roots:
        raise ValueError("No training roots stored in checkpoint. Pass --calib with normalized CHW .npy files.")
    ds = WasbDataset(find_clips(roots), seq_len=n, height=h, width=w, normalize=norm,
                     horizontal_flip_p=0, skip_unusable=True, require_consecutive=True, halfpixel=halfpixel)
    if not 1 <= args.samples <= len(ds):
        raise ValueError(f"Requested {args.samples} samples from {len(ds)} usable training windows")
    for i in np.random.default_rng(args.seed).choice(len(ds), args.samples, replace=False):
        ci, center = ds._samples[i]
        yield str(ds._clips[ci]["frames"][center]), ds.get_eval_sample(i)[0].contiguous()


@torch.no_grad()
def export(net, samples, work, result, h, w):
    import onnx
    import onnxruntime as ort
    orig = HRNetDeploy(net, sigmoid=True).eval()
    graph = HRNetDeploy(optimize(net), sigmoid=True).eval()
    data, sources, probes = [], [], []
    for i, (source, x) in enumerate(samples):
        if x.shape != (3 * net._frames_in, h, w) or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"Bad calibration tensor {source}, expected normalized float32 CHW RGB")
        y = pack(x[None], net)
        file = work / f"{i:04}.npy"
        np.save(file, y[0].contiguous().numpy())
        data.append(str(file))
        sources.append(source)
        if i in (0, 21, 66):
            probes.append((x[None], y))
    if not probes:
        raise ValueError("No calibration samples")
    (work / "calib.txt").write_text("\n".join(data) + "\n")
    (result / "sources.txt").write_text("\n".join(sources) + "\n")
    path = result / "wasb.onnx"
    torch.onnx.export(graph, probes[0][1], str(path), input_names=["input"], output_names=["heatmap"],
                      opset_version=17, dynamo=False)
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    slow = {"Slice", "Split", "Reshape", "Abs"}.intersection(node.op_type for node in model.graph.node)
    if slow:
        raise ValueError(f"Unexpected operations in optimized graph: {sorted(slow)}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    errors = []
    for x, y in probes:
        target = orig(x).numpy()
        actual = session.run(None, {"input": y.numpy()})[0]
        if actual.shape != target.shape:
            raise ValueError("ONNX shape mismatch")
        err = float(np.max(np.abs(actual - target)))
        if not np.isfinite(err) or err >= 5e-5:
            raise ValueError(f"ONNX mismatch: {err}")
        errors.append(err)
    return dict(samples=len(sources), float_errors=errors, input_nchw=list(probes[0][1].shape),
                output_nchw=list(actual.shape), onnx_sha256=digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="run directory (best_nonoverlap_r4.pt) or explicit .pt")
    parser.add_argument("--target", default="rk3576", choices=["rk3562","rk3566","rk3568","rk3576","rk3588"])
    parser.add_argument("--output", type=Path, help="new bundle directory")
    parser.add_argument("--calib", type=Path, help="optional list of pre-normalized float32 RGB CHW .npy files")
    parser.add_argument("--samples", default=96, type=int)
    parser.add_argument("--seed", default=1230, type=int)
    parser.add_argument("--onnx-only", action="store_true", help="only verify and export the optimized graph")
    args = parser.parse_args()
    if args.calib and not args.calib.is_file():
        parser.error(f"Calibration list not found: {args.calib}")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    src = checkpoint(args.source)
    # Hash the exact bytes loaded even when a trainer atomically updates a best checkpoint.
    blob = src.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    ck = torch.load(BytesIO(blob), map_location="cpu", weights_only=False)
    del blob
    if ck.get("quant") or ck.get("model_ema") is None:
        raise ValueError("Expected a floating-point checkpoint with model_ema")
    cfg = ck.get("config") or {}
    m = cfg.get("model", {})
    geo = ck.get("geometry") or {}
    if m.get("input_mode", "rgb") != "rgb":
        raise ValueError("This deployment path requires RGB input")
    h, w = int(geo.get("height", m.get("height", 360))), int(geo.get("width", m.get("width", 640)))
    hp = bool(geo.get("halfpixel", m.get("letterbox_halfpixel", False)))
    norm = m.get("normalize") or dict(mean=[.485,.456,.406], std=[.229,.224,.225])
    net = from_state(ck["model_ema"], norm_mean=norm["mean"], norm_std=norm["std"]).eval()
    n = net._frames_in
    if (m.get("frames_in", n), m.get("frames_out", net._frames_out)) != (n, net._frames_out):
        raise ValueError("Model frame counts differ from the saved configuration")
    suffix = "onnx" if args.onnx_only else args.target
    dest = (args.output or ROOT / "outputs" / "rknn" / src.parent.name / f"{src.stem}-{sha[:10]}-{suffix}").resolve()
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Choose a new --output.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".ptq-") as tmp:
        work = Path(tmp)
        result = work / "bundle"
        result.mkdir()
        samples = calibration(args, cfg, n, h, w, norm, hp)
        info = export(net, samples, work, result, h, w)
        print(f"Float verification passed: {info}", flush=True)
        info.update(checkpoint=str(src), weights="model_ema", checkpoint_sha256=sha,
                    epoch=int(ck.get("epoch", -1))+1, target=suffix, frames_in=n,
                    frames_out=net._frames_out, normalization=norm, halfpixel=hp, color="RGB",
                    motion_scale=MOTION_SCALE if net._residual_input else None,
                    temporal_4d=net.temporal_stem is not None, output_activation="sigmoid")
        if not args.onnx_only:
            print(f"Building {args.target} INT8 PTQ. Progress log: {result / 'build.log'}", flush=True)
            rknn = result / "wasb.rknn"
            cmd = [str(ROOT / "wasb"), "rknn", "--onnx", str(result / "wasb.onnx"),
                   "--target", args.target, "--calib", str(work / "calib.txt"), "--output", str(rknn)]
            with (result / "build.log").open("w") as log:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode or not rknn.is_file() or not rknn.stat().st_size:
                raise RuntimeError((result / "build.log").read_text(errors="replace")[-3000:])
            info.update(rknn_sha256=digest(rknn), quantization="INT8 PTQ")
        shutil.copyfile(Path(__file__).with_name("wasb_ptq_input.py"), result / "preprocess.py")
        (result / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        result.rename(dest)
    print(f"Published {dest}")


if __name__ == "__main__":
    main()
