#!/usr/bin/env python3
"""从原尺寸训练集重建 512x288 数据集（帧 + 标签），**直接覆盖目标目录**。

背景：训练实际读的是 ``data/tennis_512x288/``，它是 2026-10-16 从原尺寸
``data/tennis/train/train_tennis_v1`` 预缩出来的。2026-10-18 用户重新 check
了原尺寸标签（可能还删帧/改帧），所以按当前原尺寸帧列表把 512 副本整个重建。

重建口径必须与建库时一致（否则与旧 512 / 历史指标不可比）：

- 每帧走 ``ball_detect.letterbox.apply_letterbox``：
  ``INTER_LINEAR`` + 灰边 114 + 居中 padding，``halfpixel=False``
- 16:9 输入下与 ``cv2.resize(img, (512, 288))`` 逐像素等价
- 输出帧统一存 **无损 PNG**（不沿用 JPEG，避免二次压缩伪影）
- 标签坐标用同一个 transform：``x*scale + pad_x``，写 4 位小数
- 负样本行格式与现库一致：``0000.png,0,0,0,0``

**覆盖语义**：每个 clip 先清空目标 ``frames/`` 再写，保证不会残留源端已删除
的旧帧；``Labels.csv`` 整文件重写。原尺寸源目录只读，不会被修改。

用法::

    # 先看统计（不写文件）
    python -m ball_detect.tools.rebuild_512_dataset --dry-run

    # 直接重建并覆盖（默认目标 data/tennis_512x288/train/train_tennis_v1）
    python -m ball_detect.tools.rebuild_512_dataset

    # 只重建指定 clip
    python -m ball_detect.tools.rebuild_512_dataset --clips 261012_001 261012_002
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import cv2

from ball_detect.letterbox import PAD_VALUE, apply_letterbox, build_letterbox_transform

HEADER = ["file name", "visibility", "x-coordinate", "y-coordinate",
          "status", "usable"]
IMG_EXTS = (".png", ".jpg", ".jpeg")


def find_label(clip: Path) -> Path | None:
    for n in ("Labels.csv", "Label.csv"):
        if (clip / n).is_file():
            return clip / n
    return None


def frame_idx(name: str) -> int:
    digits = "".join(ch for ch in Path(name).stem if ch.isdigit())
    return int(digits) if digits else -1


def read_labels(path: Path) -> tuple[dict[int, list[str]], list[str]]:
    """按帧号索引标签行，返回 (map, warnings)。"""
    by_idx: dict[int, list[str]] = {}
    warns: list[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return by_idx, ["空 label 文件"]
    for r in rows[1:]:
        if not r:
            continue
        idx = frame_idx(r[0])
        if idx < 0:
            warns.append(f"无法解析帧号: {r}")
            continue
        if idx in by_idx:
            warns.append(f"重复帧号 {idx}: {r[0]}")
        by_idx[idx] = r
    return by_idx, warns


def list_frames(frames_dir: Path) -> list[Path]:
    out = [p for p in frames_dir.iterdir()
           if p.is_file() and p.suffix.lower() in IMG_EXTS and frame_idx(p.name) >= 0]
    return sorted(out, key=lambda p: frame_idx(p.name))


def rebuild_clip(src_clip: Path, dst_clip: Path, width: int, height: int,
                 halfpixel: bool, dry_run: bool) -> dict:
    src_lp = find_label(src_clip)
    frames = list_frames(src_clip / "frames")
    info = {"clip": src_clip.name, "frames": len(frames), "vis": 0, "neg": 0,
            "no_label": 0, "label_without_frame": 0, "warnings": []}
    if src_lp is None:
        info["warnings"].append("缺 label 文件")
        return info
    if not frames:
        info["warnings"].append("没有帧")
        return info

    probe = cv2.imread(str(frames[0]))
    if probe is None:
        info["warnings"].append(f"读不出帧: {frames[0]}")
        return info
    h, w = probe.shape[:2]
    lb = build_letterbox_transform(w, h, width, height, halfpixel=halfpixel)
    info.update({"src_w": w, "src_h": h, "scale": lb.scale,
                 "pad_x": lb.pad_x, "pad_y": lb.pad_y})

    labels, warns = read_labels(src_lp)
    info["warnings"].extend(warns)
    seen: set[int] = set()
    out_rows: list[list[str]] = []

    dst_frames = dst_clip / "frames"
    if not dry_run:
        # 先清空旧帧，确保源端已删除的帧不会残留在 512 库里
        if dst_frames.exists():
            shutil.rmtree(dst_frames)
        dst_frames.mkdir(parents=True, exist_ok=True)

    for fp in frames:
        idx = frame_idx(fp.name)
        seen.add(idx)
        im = cv2.imread(str(fp))
        if im is None:
            info["warnings"].append(f"读不出帧: {fp.name}")
            continue
        if im.shape[1] != w or im.shape[0] != h:
            info["warnings"].append(
                f"同 clip 内分辨率不一致: {fp.name} {im.shape[1]}x{im.shape[0]} "
                f"(clip 按 {w}x{h} 处理)")
        out_name = Path(fp.name).stem + ".png"
        if not dry_run:
            cv2.imwrite(str(dst_frames / out_name),
                        apply_letterbox(im, lb, pad_value=PAD_VALUE))

        row = labels.get(idx)
        status = (row[4] if row and len(row) > 4 else "0") or "0"
        usable = (str(row[5]).strip() if row and len(row) > 5
                  and str(row[5]).strip() else "1")
        vis = (row[1] if row and len(row) > 1 else "0").strip() or "0"
        if row is None:
            info["no_label"] += 1
        if vis in ("1", "2", "3"):
            try:
                mx, my = lb.raw_to_model(float(row[2]), float(row[3]))
            except (ValueError, IndexError, TypeError):
                info["warnings"].append(f"坏坐标，按负样本处理: {row}")
                vis = "0"
            else:
                info["vis"] += 1
                out_rows.append([out_name, vis, f"{mx:.4f}", f"{my:.4f}",
                                 status, usable])
                continue
        info["neg"] += 1
        out_rows.append([out_name, "0", "0", "0", status, usable])

    info["label_without_frame"] = len(set(labels) - seen)
    if not dry_run:
        with open(dst_clip / "Labels.csv", "w", newline="", encoding="utf-8") as f:
            w_ = csv.writer(f)
            w_.writerow(HEADER)
            w_.writerows(out_rows)
        meta = {k: v for k, v in info.items() if k != "warnings"}
        meta["halfpixel"] = halfpixel
        meta["label_geometry"] = "pixel_center" if halfpixel else "legacy"
        meta["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (dst_clip / "build_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="重建 512x288 训练集（帧 + 标签，直接覆盖）")
    ap.add_argument("--src-root", default="data/tennis/train/train_tennis_v1")
    ap.add_argument("--dst-root", default="data/tennis_512x288/train/train_tennis_v1")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--halfpixel", action="store_true",
                    help="与建库口径一致才开；现 512 库是 halfpixel=False 建的")
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写任何文件")
    args = ap.parse_args()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)
    if not src_root.is_dir():
        raise SystemExit(f"[Error] 源目录不存在: {src_root}")
    if not args.dry_run:
        dst_root.mkdir(parents=True, exist_ok=True)

    clips = sorted(p for p in src_root.iterdir()
                   if p.is_dir() and (args.clips is None or p.name in args.clips))
    if not clips:
        raise SystemExit("[Error] 没匹配到 clip")

    t0 = time.time()
    infos = []
    for i, clip in enumerate(clips, 1):
        info = rebuild_clip(clip, dst_root / clip.name, args.width, args.height,
                            args.halfpixel, args.dry_run)
        infos.append(info)
        print(f"[{i}/{len(clips)}] {clip.name}: frames={info['frames']} "
              f"vis={info['vis']} neg={info['neg']} "
              f"no_label={info['no_label']} orphan_labels={info['label_without_frame']} "
              f"{'DRY-RUN' if args.dry_run else 'OK'}", flush=True)
        for w in info["warnings"][:3]:
            print(f"    [warn] {w}")

    total = {
        "clips": len(infos),
        "frames": sum(x["frames"] for x in infos),
        "vis": sum(x["vis"] for x in infos),
        "neg": sum(x["neg"] for x in infos),
        "no_label": sum(x["no_label"] for x in infos),
        "orphan_labels": sum(x["label_without_frame"] for x in infos),
        "warnings": sum(len(x["warnings"]) for x in infos),
        "seconds": round(time.time() - t0, 1),
        "halfpixel": args.halfpixel,
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "dry_run": args.dry_run,
    }
    print("\n" + json.dumps(total, ensure_ascii=False, indent=2))
    if not args.dry_run:
        (dst_root / "REBUILD_SUMMARY.json").write_text(
            json.dumps({"total": total, "clips": infos}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
