#!/usr/bin/env python3
"""生成 RKNN PTQ 的校准集：归一化后的 NCHW `.npy` + `dataset.txt`。

RKNN 的校准数据要求：**NCHW、float32、已是模型期望的预处理结果**（所以
`rknn.config` 里 mean=0/std=1）。9 通道输入没法用图片文件，必须 npy。

注意用**训练集**做校准，不要用验证集 —— 否则 PTQ 会"见过"评测数据，数字偏乐观。

用法::

    python -m ball_detect.tools.calib_wasb \\
        --data data/tennis_640x360/train/tracknetv1 --games 1 2 3 4 5 \\
        --height 360 --width 640 --num 200 \\
        --out runs/tennis/wasb_640_qat/calib
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ball_detect.datasets.tracknet import TrackNetDataset
from ball_detect.evaluation.heatmap_eval import _make_loader


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 RKNN 校准集（npy + dataset.txt）")
    ap.add_argument("--data", default="data/tennis_640x360/train/tracknetv1",
                    help="TrackNet 根目录（game*/Clip* 结构）")
    ap.add_argument("--games", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--clips", nargs="+", default=None,
                    help="改用任意 clip 目录（走 WasbDataset）")
    ap.add_argument("--seq-len", type=int, default=3)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--num", type=int, default=200, help="采样多少个窗口")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--normalize", default="imagenet", choices=["rgb", "imagenet"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.clips:
        from ball_detect.datasets.wasb import WasbDataset, find_clips
        ds = WasbDataset(find_clips(args.clips), seq_len=args.seq_len,
                         height=args.height, width=args.width)
        norm = "rgb"   # WasbDataset 内部已归一化
    else:
        ds = TrackNetDataset(args.data, games=tuple(args.games),
                             seq_len=args.seq_len,
                             height=args.height, width=args.width)
        norm = args.normalize
    if len(ds) == 0:
        raise SystemExit("校准集为空")

    loader = _make_loader(ds, norm, args.batch, args.workers, False, "calib")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    n = 0
    for batch in loader:
        x = batch[0]
        for j in range(x.shape[0]):
            p = out / f"{n:05d}.npy"
            np.save(p, x[j].detach().cpu().numpy().astype(np.float32))
            lines.append(str(p.resolve()))
            n += 1
            if n >= args.num:
                break
        if n >= args.num:
            break

    txt = out / "dataset.txt"
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"calib: {n} 个窗口 -> {out}  (dataset.txt: {txt})")
    print(f"  shape {tuple(x[0].shape)}  normalize={norm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
