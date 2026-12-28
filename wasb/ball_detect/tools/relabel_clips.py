#!/usr/bin/env python3
"""用指定权重对 **已存在的 clip** 重新推理，只重写 Labels.csv，不动 frames/。

与 ``build_ball_pseudo_dataset.py`` 的区别：那个是从**视频**从头产（frames + labels
全重建），会把去重成果丢掉。本脚本读现有 ``frames/``，因此保留所有去重/人工删帧的
成果 —— 那些是实打实的工作量（如 261012_221 去过 216 帧）。

推理口径与 ``build_ball_pseudo_dataset.py`` 逐项对齐：
  - ``load_model``（EMA 优先）+ letterbox + ImageNet 归一化
  - 3-in-1-out 窗口 ``[t-1, t, t+1]``，边界帧用自身补齐
  - 默认 ``--decode concomp`` / ``--threshold 0.5``
  - 坐标经 ``lb.model_to_raw`` 映射回原图，**写成浮点**（2 位小数）

用法::

    # 先看会改什么（不落盘）
    python -m ball_detect.tools.relabel_clips \
        --weights runs/tennis/wasb_finetune_v7_v1data/best_f1.pt \
        --root data/tennis/train/train_tennis_v1 --names 168 172 174 --dry-run

    # 真跑
    python -m ball_detect.tools.relabel_clips \
        --weights runs/tennis/wasb_finetune_v7_v1data/best_f1.pt \
        --root data/tennis/train/train_tennis_v1 --names 168-256
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ball_detect.engine.infer_heatmap import load_model, preprocess
from ball_detect.models.postprocessors.decode import decode_dets

CSV_HEADER = ["file name", "visibility", "x-coordinate", "y-coordinate",
              "status", "usable"]


def parse_names(spec: str) -> list[int]:
    """``"168-256"`` 或 ``"168,172,174"`` -> [168, 169, ..., 256]。"""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def label_path(clip: Path) -> Path:
    for n in ("Labels.csv", "Label.csv"):
        if (clip / n).is_file():
            return clip / n
    raise FileNotFoundError(f"{clip} 下找不到 Labels.csv / Label.csv")


def read_rows(p: Path) -> list[list[str]]:
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[1:] if rows else []


def main() -> int:
    ap = argparse.ArgumentParser(description="对已有 clip 重新推理，只重写 Labels.csv（浮点坐标）")
    ap.add_argument("--weights", required=True, help="WASB 权重（优先取 model_ema）")
    ap.add_argument("--root", required=True, help="clip 的父目录")
    ap.add_argument("--names", required=True,
                    help='clip 名后缀，如 "168-256" 或 "168,172"；会拼成 261012_<n>')
    ap.add_argument("--prefix", default="261012_", help="clip 名前缀（默认 261012_）")
    ap.add_argument("--decode", default="concomp", help="解码方式（需含 concomp 才有置信度语义）")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--dark-blur-kernel", type=int, default=11)
    ap.add_argument("--normalize", default="imagenet", choices=["none", "imagenet"])
    ap.add_argument("--max-frames", type=int, default=0, help="每个 clip 只处理前 N 帧（0=全部，冒烟用）")
    ap.add_argument("--backup-dir", default="tmp/relabel_backup", help="旧 Labels.csv 的备份目录")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", action="store_true", help="只统计不落盘")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.root)
    names = parse_names(args.names)
    clips = []
    for n in names:
        c = root / f"{args.prefix}{n:03d}"
        if not c.is_dir():
            c = root / f"{args.prefix}{n}"      # 兼容不带前导零的命名
        if c.is_dir():
            clips.append(c)
        else:
            print(f"[skip] 目录不存在: {root / (args.prefix + str(n))}")
    if not clips:
        raise SystemExit("[Error] 没匹配到任何 clip")
    print(f"权重   : {args.weights}")
    print(f"clip   : {len(clips)} 个  ({clips[0].name} … {clips[-1].name})")
    print(f"解码   : {args.decode} threshold={args.threshold} device={device}"
          f"{'  [DRY-RUN]' if args.dry_run else ''}")

    model = load_model(args.weights, device)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = Path(args.backup_dir) / stamp

    totals = {"clips": 0, "frames": 0, "vis": 0, "absurd": 0}
    t_start = time.time()

    with torch.no_grad():
        for ci, clip in enumerate(clips, 1):
            lp = label_path(clip)
            old_rows = read_rows(lp)
            frames_dir = clip / "frames"
            if not frames_dir.is_dir():
                print(f"[skip] {clip.name}: 没有 frames/")
                continue

            # 按 Labels.csv 里的文件名顺序取帧，保证 1:1 对应关系不被破坏
            names_on_disk = {p.name for p in frames_dir.iterdir()}
            fnames = [r[0] for r in old_rows if r and r[0] in names_on_disk]
            if len(fnames) != len(old_rows):
                print(f"[warn] {clip.name}: Labels.csv 有 {len(old_rows)} 行，"
                      f"其中 {len(fnames)} 个文件在 frames/ 里")
            imgs = []
            for fn in fnames:
                im = cv2.imread(str(frames_dir / fn), cv2.IMREAD_COLOR)
                if im is None:
                    raise SystemExit(f"[Error] 读不出帧: {frames_dir / fn}")
                imgs.append(im)
            n = len(imgs)
            if n == 0:
                continue
            if args.max_frames:
                n = min(n, args.max_frames)

            new_rows = []
            n_vis = 0
            for t in range(n):
                f0 = imgs[t - 1] if t >= 1 else imgs[t]
                f2 = imgs[t + 1] if t <= n - 2 else imgs[t]
                x, lb = preprocess([f0, imgs[t], f2], device, args.normalize)
                outv = model(x)
                if isinstance(outv, dict):
                    outv = outv[0]
                hm = torch.sigmoid(outv)[0, 1].cpu().numpy()   # 中间帧热图
                dets = decode_dets(hm, args.decode, args.threshold,
                                   blur_kernel_size=args.dark_blur_kernel)
                if dets:
                    best = max(dets, key=lambda d: d["score"])
                    cx, cy = lb.model_to_raw(best["xy"][0], best["xy"][1])
                    new_rows.append([fnames[t], 1, f"{cx:.2f}", f"{cy:.2f}",
                                     0, 1])
                    n_vis += 1
                else:
                    # 负样本坐标留空；usable=1（重跑 relabel 会重置人工标记）
                    new_rows.append([fnames[t], 0, "", "", "", 1])

            if not args.dry_run:
                backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lp, backup_dir / f"{clip.name}_{lp.name}")
                with open(lp, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(CSV_HEADER)
                    w.writerows(new_rows)

            totals["clips"] += 1
            totals["frames"] += n
            totals["vis"] += n_vis
            print(f"  [{ci}/{len(clips)}] {clip.name}: {n} 帧, 可见 {n_vis} "
                  f"({n_vis / n * 100:.1f}%)", flush=True)

    dt = time.time() - t_start
    print(f"\n完成: {totals['clips']} clip / {totals['frames']} 帧 / 可见 {totals['vis']} "
          f"({totals['vis'] / max(totals['frames'], 1) * 100:.1f}%)  用时 {dt:.0f}s")
    if args.dry_run:
        print("（DRY-RUN，未写任何文件）")
    else:
        print(f"旧 Labels.csv 备份在: {backup_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
