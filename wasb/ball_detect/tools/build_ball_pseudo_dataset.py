"""用 WASB 热图模型给网球视频产伪标注，目录结构与训练集完全一致。

输出与 ``data/tennis/train/gridtracknet/match1`` 同构::

    <out>/frames/0000.png                      所有帧（含判为无球的负样本帧）
    <out>/Labels.csv                           file name,visibility,x-coordinate,y-coordinate,status
    <out>/visuals/<clip>_f0000.jpg             叠加预测点的可视化（--visuals，便于肉眼验收）
    <out>.conf.csv                             逐帧峰值 conf + 像素坐标（--dump-conf，可离线重切阈值）

关键口径（与 ball_detect 训练评测 / ai_coach_infer 生产推理保持一致）：

- **3-in-1-out（center）**：第 t 帧用窗口 ``[t-1, t, t+1]`` 推理，取中间输出通道 ``hm[1]``，
  边界帧用自身补齐（同 ``infer_heatmap.process_video`` 的 center 分支）。
- **阈值 0.5**：热图 sigmoid 后峰值 < 0.5 记 ``visibility=0``。
  该值是全链路硬口径 —— 训练评测 ``heatmap_eval.evaluate``、视频推理 ``infer_heatmap``、
  生产 ``ai_coach_infer`` 的 ``models/manifest.yaml:tennis_detector.postprocess.threshold`` 均为 0.5。
- **连通域解码** ``decode_concomp``（默认），多候选取 score 最高。另提供 ``--decode dark``
  （DARK 分布感知解码，逐行对齐 mmpose ``codecs/utils/refinement.py``）；实测两者在产标注上
  打平，故默认不改，见该参数的 help。
  **不接 tracker** —— tracker 会主动丢弃判定，可能误删真实球，产标签时应保守。

负样本行按参照格式留空坐标：``0060.png,0,,,``

用法::

    python -m ball_detect.tools.build_ball_pseudo_dataset \
        --video data/tennis/train/train_tennis_v1/261012_001.mp4 \
        --weights runs/tennis/wasb_512_v5_musgd_ema/best_f1.pt \
        --out data/tennis/train/train_tennis_v1/261012_001 \
        --visuals
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from ball_detect.engine.infer_heatmap import H, W, load_model, preprocess
from ball_detect.letterbox import build_letterbox_transform
from ball_detect.models.postprocessors.decode import decode_dets

CSV_HEADER = ["file name", "visibility", "x-coordinate", "y-coordinate",
              "status", "usable"]
VIS_COLOR = (0, 0, 255)      # 预测点：红（BGR）
VIS_RADIUS = 9


def _overlay(frame, xy, conf, idx):
    """帧上叠加预测点 + 置信度，供肉眼验收伪标注。"""
    vis = frame.copy()
    if xy is not None:
        px, py = int(round(xy[0])), int(round(xy[1]))
        cv2.circle(vis, (px, py), VIS_RADIUS, VIS_COLOR, 2, cv2.LINE_AA)
        cv2.line(vis, (px - VIS_RADIUS - 5, py), (px + VIS_RADIUS + 5, py), VIS_COLOR, 1, cv2.LINE_AA)
        cv2.line(vis, (px, py - VIS_RADIUS - 5), (px, py + VIS_RADIUS + 5), VIS_COLOR, 1, cv2.LINE_AA)
        label = f"#{idx} {conf:.3f} ({px},{py})"
    else:
        label = f"#{idx} invisible (max {conf:.3f})"
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, VIS_COLOR, 2, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser(description="WASB 热图模型产网球视频伪标注（训练集格式）")
    ap.add_argument("--video", required=True, help="输入视频路径")
    ap.add_argument("--weights", required=True, help="WASB 权重（优先取 model_ema）")
    ap.add_argument("--out", required=True, help="输出 clip 目录（将创建 frames/ + Labels.csv）")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--decode", default="concomp",
                    choices=["concomp", "dark", "softargmax", "argmax"],
                    help="默认 concomp（连通域质心）—— 实测与 DARK 打平：P/F1 略优、"
                         "朝中心偏置显著更低（+0.18 vs +0.29），MDE 略逊 0.028px（容差的 0.7%%，"
                         "不可测量）。且已产出的 clip 标签就是这个口径，换 DARK 会引入不一致。"
                         "dark=DARK 分布感知解码（mmpose 口径），可用 --decode dark 对照")
    ap.add_argument("--dark-blur-kernel", type=int, default=11,
                    help="DARK 热图调制的高斯核（奇数）；本仓 sigma=2.5")
    ap.add_argument("--normalize", default="imagenet", choices=["none", "imagenet"])
    ap.add_argument("--frame-format", default="png", choices=["png", "jpg"],
                    help="帧存成 png（默认，无损）还是 jpg（省 ~6 倍体积）。"
                         "实测 q90 对模型输出的影响：命中点位移中位 0.031px（容差 4px），"
                         "可见性判定 248/250 一致 —— 训练集里本就有 47%% 的 jpg 帧")
    ap.add_argument("--jpg-quality", type=int, default=90, help="--frame-format jpg 时的质量")
    ap.add_argument("--visuals", action="store_true",
                    help="额外写 visuals/<clip>_f%04d.jpg 叠加图（约 +300MB/千帧）")
    ap.add_argument("--dump-conf", action="store_true",
                    help="[默认关闭] 额外写 <out>.conf.csv（逐帧峰值 conf），供离线重切阈值。"
                         "仅做实验排查时用，正常产数据不要开")
    ap.add_argument("--dry-run", action="store_true",
                    help="只跑推理统计 conf 分布，不落帧/标签（用于先看阈值是否合理）")
    ap.add_argument("--max-frames", type=int, default=0, help="只处理前 N 帧（0=全部）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true",
                    help="允许写入已存在的非空输出目录（默认拒绝，避免覆盖已修正的标注）")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.is_file():
        raise SystemExit(f"[Error] 视频不存在: {video}")

    out = Path(args.out)
    frames_dir = out / "frames"
    visuals_dir = out / "visuals"
    if args.dry_run:
        # 只统计 conf 分布，不落任何文件（除最后的 conf 侧车）
        args.visuals = False
    else:
        if frames_dir.is_dir() and any(frames_dir.iterdir()) and not args.overwrite:
            raise SystemExit(
                f"[Error] 输出目录已有帧，拒绝覆盖: {frames_dir}\n"
                f"        人工修正过的标注很贵，确认要重产请显式加 --overwrite")
        frames_dir.mkdir(parents=True, exist_ok=True)
        if args.visuals:
            visuals_dir.mkdir(parents=True, exist_ok=True)
    clip_name = out.name

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)
    print(f"weights={args.weights} normalize={args.normalize} "
          f"threshold={args.threshold} device={device}")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"[Error] 打不开视频: {video}")
    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # letterbox 逆映射（不是按轴除的拉伸逆变换）。视频全程同尺寸，算一次即可。
    lb = build_letterbox_transform(ow, oh, W, H)
    print(f"video {ow}x{oh} frames={total}  ->  {out}")

    rows = []
    conf_rows = []
    n_vis = 0
    ok, cur = cap.read()
    if not ok:
        raise SystemExit(f"[Error] 视频读不出帧: {video}")
    prev = None
    t = 0
    with torch.no_grad():
        while True:
            ok, nxt = cap.read()
            has_next = ok
            nxt_f = nxt if has_next else cur
            # 3-in-1-out：窗口 [t-1, t, t+1]，边界帧用自身补齐
            f0 = prev if prev is not None else cur
            x, _ = preprocess([f0, cur, nxt_f], device, args.normalize)
            outv = model(x)
            if isinstance(outv, dict):
                outv = outv[0]
            hm = torch.sigmoid(outv)[0, 1].cpu().numpy()   # 中间帧热图

            peak = float(hm.max())
            dets = decode_dets(hm, args.decode, args.threshold,
                               blur_kernel_size=args.dark_blur_kernel)
            xy = None
            if dets:
                best = max(dets, key=lambda d: d["score"])
                xy = lb.model_to_raw(best["xy"][0], best["xy"][1])

            fname = f"{t:04d}.{args.frame_format}"
            if not args.dry_run:
                if args.frame_format == "png":
                    cv2.imwrite(str(frames_dir / fname), cur)
                else:
                    # 用 .jpg 后缀必须显式传质量参数，否则 OpenCV 默认 95
                    cv2.imwrite(str(frames_dir / fname), cur,
                                [cv2.IMWRITE_JPEG_QUALITY, args.jpg_quality])

            if xy is not None:
                n_vis += 1
                # 保留亚像素：原先 int(round(...)) 把模型解出的浮点压成整数，而训练端
                # (ball_detect 的 float(row["x-coordinate"]))本来就收浮点，白丢精度。
                # 与下面 conf_rows 同一约定（2 位小数，源分辨率下误差 0.005px）。
                rows.append([fname, 1, f"{xy[0]:.2f}", f"{xy[1]:.2f}", 0, 1])
            else:
                # 同参照：负样本坐标留空；usable=1（人工复核时可改成 0）
                rows.append([fname, 0, "", "", "", 1])

            conf_rows.append([fname, f"{peak:.6f}",
                              f"{xy[0]:.2f}" if xy else "", f"{xy[1]:.2f}" if xy else ""])

            if args.visuals:
                cv2.imwrite(str(visuals_dir / f"{clip_name}_f{t:04d}.jpg"),
                            _overlay(cur, xy, peak, t),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])

            t += 1
            if (t % 300 == 0):
                print(f"  {t}/{total or '?'}  可见 {n_vis}", flush=True)
            if args.max_frames and t >= args.max_frames:
                break
            prev = cur
            if not has_next:
                break
            cur = nxt_f

    cap.release()

    n = len(rows)
    if args.dry_run:
        confs = np.array([float(r[1]) for r in conf_rows])
        print(f"\n[dry-run] {n} 帧，未落任何帧/标签。峰值 conf 分布：")
        print(f"  min {confs.min():.4f}  p25 {np.percentile(confs,25):.4f}  "
              f"中位 {np.median(confs):.4f}  p75 {np.percentile(confs,75):.4f}  max {confs.max():.4f}")
        print(f"  {'阈值':>7s} {'可见帧':>8s} {'占比':>8s}")
        for thr in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5):
            k = int((confs >= thr).sum())
            print(f"  {thr:7.2f} {k:8d} {k/max(n,1)*100:7.1f}%")
    else:
        with open(out / "Labels.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(CSV_HEADER)
            w.writerows(rows)
        print(f"\n完成: {n} 帧 -> {frames_dir}")
        print(f"可见 {n_vis} ({n_vis/max(n,1)*100:.1f}%) / "
              f"负样本 {n - n_vis} ({100 - n_vis/max(n,1)*100:.1f}%)")
        print(f"标签: {out / 'Labels.csv'}")
        if args.visuals:
            print(f"可视化: {visuals_dir}")

    if args.dump_conf:
        conf_path = out.parent / f"{clip_name}.conf.csv"
        with open(conf_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file name", "peak_conf", "x", "y"])
            w.writerows(conf_rows)
        print(f"conf 侧车: {conf_path}（离线重切阈值用，不参与训练）")


if __name__ == "__main__":
    sys.exit(main())
