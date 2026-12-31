"""用 WASB 在训练 clip 上生成 rectifier 训练数据（TrackNetV3 式两阶段）。

对每个 clip 按非重叠窗口输出逐帧热图，DARK 解码 + OnlineTracker（不补帧），
输出：

    <out>/<source>/<clip>.csv
    列: frame,x,y,vis,gt_x,gt_y,gt_vis,inpaint_mask

并写 manifest.json 供 rectifier 数据集读取。inpaint_mask 的生成逻辑与
TrackNetV3 `generate_inpaint_mask` 一致：只标球仍在画面内（Y > h*0.05）的
连续不可见空洞。

用法::

    .venv/bin/python -m ball_detect.tools.dump_wasb_predictions \
        --weights runs/tennis/wasb_512_v4_musgd_all_ema_supp/last.pt \
        --out runs/tennis/rectifier_data/wasb_preds \
        --max-per-source 60 --device cuda:4
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ball_detect.datasets.wasb import (_find_label, _frame_idx, WasbDataset,
                                       find_clips)
from ball_detect.letterbox import apply_letterbox
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.postprocessors.decode import decode_dets
from ball_detect.models.postprocessors.tracker import OnlineTracker

PROJECT = Path(__file__).resolve().parent.parent.parent
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

DEFAULT_ROOTS = {
    "gridtracknet": "data/tennis_512x288/train/gridtracknet",
    "racketvision": "data/tennis_512x288/train/racketvision",
    "event": "data/tennis_512x288/train/261127",  # 2026-11-27 起旧 event 家族被 261127 取代
    "tracknetv1": "data/tennis_512x288/train/tracknetv1",
    "train_tennis_v1": "data/tennis_512x288/train/train_tennis_v1",
    "train_tennis_sv": "data/tennis_512x288/train/train_tennis_sv/261022",
}


def _abs(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT / q


def load_wasb(path: str, device: str):
    d = torch.load(_abs(path), map_location="cpu", weights_only=False)
    sd = d.get("model_ema") or d.get("model")
    if sd is None:
        sd = d.get("model_state_dict", d)
    sd = {k.replace("hrnet.", ""): v for k, v in sd.items()}
    from ball_detect.models.wasb_checkpoint import from_state
    model = from_state(sd).to(device).eval()
    model.geometry = d.get("geometry") or {}
    print(f"loaded {path} (epoch={d.get('epoch')})", flush=True)
    return model


def load_frames(clip, width: int, height: int):
    """读取 clip 全部帧并 letterbox 到模型输入，返回 list[np.ndarray]。"""
    out = []
    for fp in clip["frames"]:
        img = cv2.imread(fp, cv2.IMREAD_COLOR)
        if img is None:
            out.append(None)
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = apply_letterbox(img, clip["lb"])          # uint8, 与 dataset 一致
        out.append(img.astype(np.float32) / 255.0)
    return out


def make_batch(frames, idxs, frames_in=3):
    """[t-1,t,t+1] 三帧拼成 9 通道并归一化。"""
    xs = []
    n = len(frames)
    for t in idxs:
        r = frames_in // 2
        imgs = [frames[min(n - 1, max(0, j))] for j in range(t - r, t + r + 1)]
        if any(im is None for im in imgs):
            xs.append(np.zeros((3 * frames_in, *next(im.shape[:2] for im in frames if im is not None)), np.float32))
            continue
        xs.append(np.concatenate([np.moveaxis(im, -1, 0) for im in imgs], axis=0))
    x = torch.from_numpy(np.stack(xs, 0))
    # 三帧各 3 通道 -> 9 通道，mean/std 按帧重复
    mean = torch.tensor(MEAN).repeat(frames_in).view(1, -1, 1, 1)
    std = torch.tensor(STD).repeat(frames_in).view(1, -1, 1, 1)
    return (x - mean) / std


def generate_inpaint_mask(pred_y, pred_vis, th_h: float):
    """与 TrackNetV3 generate_inpaint_mask 相同的空洞 mask。"""
    y = np.asarray(pred_y, dtype=np.float64)
    vis = np.asarray(pred_vis, dtype=np.int64)
    mask = np.zeros_like(y, dtype=np.int64)
    n = len(vis)
    i = j = 0
    while j < n:
        while i < n - 1 and vis[i] == 1:
            i += 1
        j = i
        while j < n - 1 and vis[j] == 0:
            j += 1
        if j == i:
            break
        if i == 0 and y[j] > th_h:
            mask[:j] = 1
        elif (i > 1 and y[i - 1] > th_h) and (j < n and y[j] > th_h):
            mask[i:j] = 1
        i = j
    return mask


def main():
    ap = argparse.ArgumentParser(description="生成 rectifier 训练数据（WASB 预测 + 真实 mask）")
    ap.add_argument("--protocol", choices=["nonoverlap", "center"], default="nonoverlap")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", default=None,
                    help="逗号分隔的 source=path；默认内置 6 个训练源")
    ap.add_argument("--max-per-source", type=int, default=60, help="每个 source 最多取多少 clip")
    ap.add_argument("--max-frames-per-clip", type=int, default=0, help="0=整段")
    ap.add_argument("--exclude-sources", default="racketvision",
                    help="逗号分隔，不参与导出的 source；racketvision 是跳帧视频，默认排除")
    ap.add_argument("--merge-manifest", action="store_true",
                    help="输出目录已有 manifest 时，保留其它 source，只替换本次导出的 source")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--dark-blur-kernel", type=int, default=11)
    ap.add_argument("--mask-th-h", type=float, default=30.0,
                    help="生成 inpaint mask 的 Y 阈值（像素）；TrackNetV3 训练 mask 用 30，<=0 表示 h*0.05")
    ap.add_argument("--height", type=int, default=None, help="模型输入高（640 模型传 360）")
    ap.add_argument("--width", type=int, default=None, help="模型输入宽（640 模型传 640）")
    ap.add_argument("--decode", default="dark", choices=["dark", "concomp"],
                    help="解码方式；640 二值圆盘模型用 concomp")
    ap.add_argument("--pred-gate", action="store_true", help="开启预测门限重捕（与推理一致）")
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    model = load_wasb(args.weights, device)
    args.height = args.height or model.geometry.get("height", 288)
    args.width = args.width or model.geometry.get("width", 512)
    out_root = _abs(args.out)
    out_root.mkdir(parents=True, exist_ok=True)   # 覆盖同名 CSV，manifest 重写

    roots = DEFAULT_ROOTS
    if args.roots:
        roots = {}
        for item in args.roots.split(","):
            name, path = item.split("=", 1)
            roots[name.strip()] = path.strip()

    merge_clips = []
    if args.merge_manifest and (out_root / "manifest.json").exists():
        old = json.loads((out_root / "manifest.json").read_text(encoding="utf-8"))
        dumped = set(roots)
        merge_clips = [c for c in old.get("clips", []) if c.get("source") not in dumped]
        print(f"merge: keep {len(merge_clips)} clips from other sources", flush=True)

    rng = random.Random(args.seed)
    manifest = {"weights": str(args.weights), "clips": merge_clips}
    t0 = time.time()
    total_frames = 0
    exclude = {s.strip() for s in str(args.exclude_sources).split(",") if s.strip()}

    for source, root in roots.items():
        if source in exclude:
            print(f"{source}: excluded", flush=True)
            continue
        clips = find_clips([_abs(root)])
        rng.shuffle(clips)
        clips = clips[:args.max_per_source]
        src_dir = out_root / source
        src_dir.mkdir(parents=True, exist_ok=True)
        print(f"{source}: {len(clips)} clips", flush=True)
        for ci, clip_path in enumerate(clips):
            # 用 WasbDataset 的 _load_clip 拿 frames/labels/letterbox
            ds = WasbDataset([clip_path], seq_len=3, height=args.height, width=args.width,
                             sigma=2.5, input_mode="rgb",
                             halfpixel=model.geometry.get("halfpixel", False))
            if not ds._clips:
                continue
            clip = ds._clips[0]
            n = len(clip["frames"])
            if n < 3:
                continue

            # tracknetv1 的 Label.csv 自带 trajectory pattern：
            #   0 = flying, 1 = hit, 2 = bouncing
            # 其它 source 的这一列全是 0，不会产生事件。
            gt_status = [0] * n
            label_path = _find_label(clip_path)
            if label_path is not None:
                by_idx = {}
                with open(label_path, newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        raw = (row.get("status") or "").strip()
                        if raw.isdigit():
                            by_idx[_frame_idx(row["file name"])] = int(raw)
                gt_status = [by_idx.get(_frame_idx(Path(p).name), 0)
                             for p in clip["frames"]]
            events = [{"frame": t, "type": "hit" if s == 1 else "bounce"}
                      for t, s in enumerate(gt_status) if s in (1, 2)]

            idxs = list(range(n))
            if args.max_frames_per_clip > 0 and n > args.max_frames_per_clip:
                start = rng.randint(0, n - args.max_frames_per_clip)
                idxs = list(range(start, start + args.max_frames_per_clip))

            frames = load_frames(clip, args.width, args.height)
            tracker = OnlineTracker(max_disp=300.0,
                                    predict_reacquire=bool(args.pred_gate),
                                    motion_prior=False)
            pred_xy = [None] * n
            pred_vis = [0] * n
            with torch.no_grad():
                from ball_detect.engine.temporal_windows import windows
                width = model._frames_in
                if args.protocol == "nonoverlap":
                    ids = [_frame_idx(Path(p).name) for p in clip["frames"]]
                    groups = list(windows(idxs, width, model._frames_out, ids))
                else:
                    groups = [(None, [t]) for t in idxs]
                for b0 in range(0, len(groups), args.batch):
                    batch = groups[b0:b0 + args.batch]
                    if args.protocol == "nonoverlap":
                        inputs = [frames[t] for ids, _ in batch for t in ids]
                        bt = range(width // 2, len(inputs), width)
                    else:
                        inputs, bt = frames, [real[0] for _, real in batch]
                    x = make_batch(inputs, bt, width).to(device)
                    out = model(x)
                    if isinstance(out, dict):
                        out = out[0]
                    if out.shape[:2] != (len(batch), model._frames_out):
                        raise ValueError(f"Unexpected WASB output {out.shape}")
                    if args.protocol == "center":
                        mid = model._frames_out // 2
                        out = out[:, mid:mid+1]
                    hms = torch.sigmoid(out).cpu().numpy()
                    for b, (_, real) in enumerate(batch):
                        for k, t in enumerate(real):
                            dets = decode_dets(hms[b, k], args.decode, args.threshold,
                                               blur_kernel_size=args.dark_blur_kernel)
                            xy, visi = tracker.update(dets)
                            if visi:
                                rx, ry = clip["lb"].model_to_raw(float(xy[0]), float(xy[1]))
                                pred_xy[t] = (rx, ry)
                                pred_vis[t] = 1

            # GT（raw 像素）
            gt_xy, gt_vis = [], []
            for t in range(n):
                v, cx, cy = clip["labels"][t]
                if v >= 1:
                    rx, ry = clip["lb"].model_to_raw(float(cx), float(cy))
                    gt_xy.append((rx, ry))
                    gt_vis.append(1)
                else:
                    gt_xy.append((0.0, 0.0))
                    gt_vis.append(0)

            # mask 与 TrackNetV3 一致：用预测 Y / visibility
            pred_y = [pred_xy[t][1] if pred_xy[t] is not None else 0.0 for t in range(n)]
            h = float(clip["lb"].orig_h)
            th_h = args.mask_th_h if args.mask_th_h > 0 else h * 0.05
            inpaint = generate_inpaint_mask(pred_y, pred_vis, th_h=th_h)

            # 保留 clip 的子目录（tracknetv1 有 game1/Clip8、game2/Clip8 …，
            # 只用 basename 会让同名 clip 互相覆盖）
            try:
                rel = Path(clip_path).resolve().relative_to(_abs(root).resolve())
            except ValueError:
                rel = Path(clip_path.name)
            if rel == Path("."):
                rel = Path(Path(clip_path).resolve().name)
            csv_path = src_dir / rel.with_suffix(".csv")
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", "x", "y", "vis", "gt_x", "gt_y",
                            "gt_vis", "inpaint_mask", "gt_status"])
                for t in range(n):
                    px, py = pred_xy[t] if pred_xy[t] is not None else ("", "")
                    gx, gy = gt_xy[t]
                    w.writerow([t, px, py, pred_vis[t], f"{gx:.3f}", f"{gy:.3f}",
                                gt_vis[t], int(inpaint[t]), gt_status[t]])
            entry = {
                "clip": rel.as_posix(),
                "source": source,
                "csv": str(csv_path.relative_to(out_root)),
                "width": int(clip["lb"].orig_w),
                "height": int(h),
                "frames": n,
            }
            if events:
                entry["events"] = events
            entry["protocol"] = args.protocol
            manifest["clips"].append(entry)
            total_frames += n
            if (ci + 1) % 10 == 0:
                print(f"  {source} {ci+1}/{len(clips)} clips, {total_frames} frames, "
                      f"{time.time()-t0:.1f}s", flush=True)

    with open(out_root / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"done. {len(manifest['clips'])} clips, {total_frames} frames -> {out_root}",
          flush=True)


if __name__ == "__main__":
    main()
