#!/usr/bin/env python3
"""在 RK3576（adb 远程 runtime）上评测 WASB：ONNX / QAT rknn / PTQ rknn。"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from rknn.api import RKNN

from ball_detect.datasets.tracknet import TrackNetDataset
from ball_detect.datasets.wasb import WasbDataset, find_clips
from ball_detect.evaluation.heatmap_eval import evaluate, OnnxHeatmapModel, RknnHeatmapModel
from ball_detect.evaluation.heatmap_metrics import merge_metrics

INPUT_SCALE = 0.018658
INPUT_ZP = -14


class RknnDeviceModel(torch.nn.Module):
    def __init__(self, path, target="rk3576", input_scale=INPUT_SCALE, input_zp=INPUT_ZP):
        super().__init__()
        self.rknn = RKNN(verbose=False)
        if self.rknn.load_rknn(path) != 0:
            raise SystemExit(f"load_rknn failed: {path}")
        if self.rknn.init_runtime(target=target) != 0:
            raise SystemExit("init_runtime failed")
        self.scale = float(input_scale)
        self.zp = int(input_zp)

    def forward(self, x):
        arr = x.detach().cpu().numpy()
        outs = []
        for i in range(arr.shape[0]):
            q = np.clip(np.round(arr[i:i + 1] / self.scale) + self.zp, -128, 127).astype(np.int8)
            y = self.rknn.inference(inputs=[q], data_format="nchw")[0]
            outs.append(np.asarray(y, dtype=np.float32))
        return torch.from_numpy(np.concatenate(outs, axis=0))

    def release(self):
        self.rknn.release()


class SubsetDataset:
    def __init__(self, base, n):
        self.base = base
        self._samples = base._samples[:n]
        self._clips = base._clips
        self.seq_len = base.seq_len
        self.start = base.start
        if hasattr(base, "halfpixel"):
            self.halfpixel = base.halfpixel

    def __len__(self):
        return len(self._samples)

    def get_eval_sample(self, i):
        return self.base.get_eval_sample(i)


def run_one(model, ds, normalize, args):
    t0 = time.time()
    m = evaluate(model, ds, "cpu", mode="concomp", protocol="all", threshold=0.5,
                 batch_size=args.batch, workers=args.workers, normalize=normalize,
                 blur_kernel_size=15, fast_dark=False, traj_fly=True,
                 fly_thresh_vis=10.0, fly_thresh_neg=20.0, fly_max_gap=10,
                 progress=not args.no_progress, desc=args.tag)
    dt = time.time() - t0
    print(f"[{args.tag}] n={len(ds)} {m.summary()} ({dt:.1f}s)", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["onnx", "rknn", "sim"], required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--data", default="data/tennis_640x360_refine/val/tracknetv1")
    ap.add_argument("--games", type=int, nargs="+", default=[8, 9, 10])
    ap.add_argument("--clip-roots", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--no-main", action="store_true", help="只评 extras，跳过 g8-10 主集")
    ap.add_argument("--out", default="")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--target", default="rk3576")
    args = ap.parse_args()

    if args.kind == "onnx":
        model = OnnxHeatmapModel(args.path)
    elif args.kind == "sim":
        model = RknnHeatmapModel(args.path, args.calib, target=args.target)
    else:
        model = RknnDeviceModel(args.path)

    results = {}
    n_main = 0
    if not args.no_main:
        main_ds = TrackNetDataset(args.data, games=tuple(args.games), seq_len=3,
                                  height=360, width=640, halfpixel=False)
        if args.limit:
            main_ds = SubsetDataset(main_ds, args.limit)
        if len(main_ds) == 0:
            raise SystemExit("main val empty")
        n_main = len(main_ds)
        results["main"] = run_one(model, main_ds, "imagenet", args)
    elif not args.clip_roots:
        raise SystemExit("--no-main requires --clip-roots")

    for i, root in enumerate(args.clip_roots):
        ds = WasbDataset(find_clips([root]), seq_len=3, height=360, width=640,
                         halfpixel=False)
        if args.limit:
            ds = SubsetDataset(ds, args.limit)
        name = root.rstrip("/").split("/")[-1]
        results[name] = run_one(model, ds, "rgb", args)

    merged = merge_metrics(list(results.values()))
    print(f"[{args.tag}] MERGED {merged.summary()}", flush=True)
    out = {"tag": args.tag, "kind": args.kind, "path": args.path,
           "n_main": n_main, "merged": merged.summary(),
           "sets": {k: v.summary() for k, v in results.items()}}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("saved", args.out)
    if args.kind == "rknn":
        model.release()


if __name__ == "__main__":
    main()
