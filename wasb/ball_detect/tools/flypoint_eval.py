"""飞点（fly point / 轨迹离群点）诊断。

现有 ``heatmap_metrics`` 只给 P/R/F1/MDE：
  - FP1（GT 可见但距离 > tolerance）只计数、**不记录距离**；
  - MDE 只在 TP（<= tolerance）上算，飞点被完全排除；
  - 没有任何时序/轨迹指标。
所以「飞点有多少、飞了多远、是不是孤立单帧」现有指标回答不了。

本工具复用与训练完全相同的评测链路（DARK 解码 / BN eval / 归一化），
逐帧收集预测并额外统计：

  1. FP1 距离分布：p50/p90/p99/max，以及 >10/20/50/100px 的数量
  2. 时序跳变：相邻帧预测位移 d_pred 的分位数；d_pred 远大于 GT 位移的「飞点对」
  3. 孤立帧：某帧有预测、前后帧都没有（典型单帧飞点）
  4. 尖峰：某帧预测离前后两个预测帧都超过 jump_px（飞出去又飞回来）
  5. 按 clip 统计 FP / 尖峰，列出最差 clip
  6. 置信度：TP / FP1 / FP2 的峰值分布
  7. 置信度阈值扫描：0.5/0.6/0.7/0.8/0.9 下的 P/R/F1 与飞点数量

为保证逐帧轨迹不被重叠窗口重复计数，这里只用**每个窗口的中间输出**
（protocol=center），而不是训练日志里的 protocol=all。

用法（项目根目录）::

    python -m ball_detect.tools.flypoint_eval \
        --ckpt runs/tennis/wasb_finetune_v5_temporal/best_f1.pt \
        --weights ema --device cuda:0 \
        --json-out runs/tennis/flypoint/temporal_best.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ball_detect.datasets.tracknet import TrackNetDataset
from ball_detect.datasets.wasb import WasbDataset, find_clips
from ball_detect.evaluation.heatmap_eval import (EvalDataset, _decode, load_model,
                                                 metric_outputs, run_model)
from ball_detect.utils.dl import worker_init_single_thread

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _abs(p: str) -> str:
    q = Path(p)
    return str(q if q.is_absolute() else _PROJECT_ROOT / q)


class _IndexedEvalDataset(EvalDataset):
    """在 EvalDataset 的基础上多返回一个样本下标 i，用于反查 clip / 帧号。"""

    def __getitem__(self, i):
        x, clip_idx, vis3, cx3, cy3, usable3 = super().__getitem__(i)
        return x, clip_idx, vis3, cx3, cy3, usable3, i


def collect_predictions(model, base, set_name: str, device, normalize: str,
                        threshold: float = 0.5, batch_size: int = 8,
                        workers: int = 2, blur_kernel_size: int = 11,
                        progress: bool = False):
    """逐帧（窗口中心）收集预测。返回 list[dict]。"""
    loader = DataLoader(
        _IndexedEvalDataset(base, normalize=normalize),
        batch_size=batch_size, shuffle=False, num_workers=workers,
        drop_last=False, pin_memory=True,
        worker_init_fn=worker_init_single_thread)

    if progress:
        try:
            from tqdm import tqdm
            loader = tqdm(loader, desc=f"{set_name}", unit="batch", ncols=88,
                          mininterval=1.0)
        except ImportError:
            pass

    recs = []
    for x, _clip_idx, _vis3, _cx3, _cy3, _usable3, idxs in loader:
        hms = metric_outputs(run_model(model, x, device), 3)          # [B, 3, H, W]，已 sigmoid
        for b in range(x.shape[0]):
            i = int(idxs[b])
            clip_idx, center = base._samples[i]
            clip = base._clips[clip_idx]
            clip_name = clip.get("name") or Path(clip["frames"][0]).parent.parent.name
            # 只用中间输出，帧号 = center；避免相邻窗口对同一帧重复计数
            f = center
            pred = _decode(hms[b, 1], "dark", None, threshold,
                           blur_kernel_size=blur_kernel_size)
            conf = float(hms[b, 1].max())
            vis, cx, cy = clip["labels"][f]
            recs.append({
                "set": set_name, "clip": str(clip_name), "frame": int(f),
                "pred": [float(pred[0]), float(pred[1])] if pred is not None else None,
                "conf": conf,
                "gt_vis": bool(vis >= 1),
                "gt": [float(cx), float(cy)] if vis >= 1 else None,
            })
    return recs


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def frame_metrics(recs, tolerance: float = 4.0):
    """与 BallMetrics 相同口径的逐帧统计 + FP1 距离分布。"""
    tp = tn = fp1 = fp2 = fn = 0
    fp1_d = []
    conf_tp, conf_fp1, conf_fp2 = [], [], []
    for r in recs:
        has_pred = r["pred"] is not None
        if r["gt_vis"]:
            if has_pred:
                d = _dist(r["pred"], r["gt"])
                if d <= tolerance:
                    tp += 1
                    conf_tp.append(r["conf"])
                else:
                    fp1 += 1
                    fp1_d.append(d)
                    conf_fp1.append(r["conf"])
            else:
                fn += 1
        else:
            if has_pred:
                fp2 += 1
                conf_fp2.append(r["conf"])
            else:
                tn += 1
    p = tp / (tp + fp1 + fp2) if (tp + fp1 + fp2) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
    neg_frames = tn + fp2
    return {
        "frames": len(recs), "tp": tp, "tn": tn, "fp1": fp1, "fp2": fp2, "fn": fn,
        "precision": p, "recall": rec, "f1": f1,
        "neg_frames": neg_frames,
        "neg_fly_rate": fp2 / neg_frames if neg_frames else 0.0,
        "fp1_dist": _dist_stats(fp1_d),
        "conf": {
            "tp": _dist_stats(conf_tp), "fp1": _dist_stats(conf_fp1),
            "fp2": _dist_stats(conf_fp2),
        },
    }


def _q(vals, q):
    return float(np.percentile(vals, q)) if len(vals) else None


def _dist_stats(vals):
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "p50": _q(a, 50), "p90": _q(a, 90), "p99": _q(a, 99),
        "max": float(a.max()),
        "gt10": int((a > 10).sum()), "gt20": int((a > 20).sum()),
        "gt50": int((a > 50).sum()), "gt100": int((a > 100).sum()),
    }


def temporal_metrics(recs, jump_px: float = 50.0, jump_factor: float = 3.0):
    """逐 clip 按帧号排序，统计跳变 / 孤立帧 / 尖峰。"""
    by_clip = defaultdict(dict)
    for r in recs:
        by_clip[(r["set"], r["clip"])][r["frame"]] = r

    pair_d_pred, pair_d_gt, jump_pairs = [], [], 0
    spikes = isolated = 0
    per_clip = {}
    for (set_name, clip), frames in by_clip.items():
        fs = sorted(frames)
        # 相邻帧预测位移
        clip_jumps = 0
        for f0, f1 in zip(fs, fs[1:]):
            if f1 != f0 + 1:
                continue
            r0, r1 = frames[f0], frames[f1]
            if r0["pred"] is None or r1["pred"] is None:
                continue
            dp = _dist(r0["pred"], r1["pred"])
            pair_d_pred.append(dp)
            dg = None
            if r0["gt_vis"] and r1["gt_vis"]:
                dg = _dist(r0["gt"], r1["gt"])
                pair_d_gt.append(dg)
            tol = jump_factor * max(dg or 0.0, 5.0)
            if dp > jump_px and dp > tol:
                jump_pairs += 1
                clip_jumps += 1

        for f in fs:
            r = frames[f]
            if r["pred"] is None:
                continue
            prev_ok = frames.get(f - 1, {}).get("pred") is not None
            next_ok = frames.get(f + 1, {}).get("pred") is not None
            if not prev_ok and not next_ok:
                isolated += 1
            elif prev_ok and next_ok:
                d_in = _dist(frames[f - 1]["pred"], r["pred"])
                d_out = _dist(r["pred"], frames[f + 1]["pred"])
                if d_in > jump_px and d_out > jump_px:
                    spikes += 1

        fm = frame_metrics(list(frames.values()))
        per_clip[f"{set_name}:{clip}"] = {
            "frames": fm["frames"], "fp1": fm["fp1"], "fp2": fm["fp2"],
            "fn": fm["fn"], "jumps": clip_jumps,
        }

    worst = sorted(per_clip.items(), key=lambda kv: kv[1]["fp1"] + kv[1]["fp2"],
                   reverse=True)[:10]
    return {
        "pairs": len(pair_d_pred),
        "d_pred": _dist_stats(pair_d_pred),
        "d_gt": _dist_stats(pair_d_gt),
        "jump_pairs": jump_pairs,
        "jump_rate": jump_pairs / len(pair_d_pred) if pair_d_pred else 0.0,
        "isolated_frames": isolated,
        "spike_frames": spikes,
        "worst_clips": [{"clip": k, **v} for k, v in worst],
    }


def threshold_sweep(recs, thresholds, jump_px: float = 50.0):
    """按峰值置信度过滤，看各阈值下的 P/R/F1 与飞点数量。"""
    out = []
    for thr in thresholds:
        eff = []
        for r in recs:
            rr = dict(r)
            if rr["pred"] is not None and rr["conf"] < thr:
                rr["pred"] = None
            eff.append(rr)
        fm = frame_metrics(eff)
        tm = temporal_metrics(eff, jump_px=jump_px)
        out.append({
            "threshold": thr, "precision": fm["precision"],
            "recall": fm["recall"], "f1": fm["f1"],
            "fp1": fm["fp1"], "fp2": fm["fp2"], "fn": fm["fn"],
            "neg_frames": fm["neg_frames"], "neg_fly_rate": fm["neg_fly_rate"],
            "fp1_gt50px": fm["fp1_dist"].get("gt50", 0),
            "jump_pairs": tm["jump_pairs"], "spike_frames": tm["spike_frames"],
            "isolated_frames": tm["isolated_frames"],
        })
    return out


def _print_set(name, recs, tolerance, jump_px):
    fm = frame_metrics(recs, tolerance)
    tm = temporal_metrics(recs, jump_px=jump_px)
    fp1d = fm["fp1_dist"]
    print(f"  {name:12s} n={fm['frames']:6d} P {fm['precision']:.4f} "
          f"R {fm['recall']:.4f} F1 {fm['f1']:.4f} | "
          f"FP1 {fm['fp1']:4d} FP2 {fm['fp2']:4d} FN {fm['fn']:5d} | "
          f"negFP {fm['neg_fly_rate']*100:5.2f}% | "
          f"FP1dist p50 {fp1d.get('p50') or 0:.1f} p90 {fp1d.get('p90') or 0:.1f} "
          f"p99 {fp1d.get('p99') or 0:.1f} max {fp1d.get('max') or 0:.1f} "
          f">50px {fp1d.get('gt50', 0)} >100px {fp1d.get('gt100', 0)}")
    print(f"  {'':12s} 跳变对 {tm['jump_pairs']:4d}/{tm['pairs']:5d} "
          f"({tm['jump_rate']*100:.2f}%) | 孤立帧 {tm['isolated_frames']:4d} | "
          f"尖峰帧 {tm['spike_frames']:4d} | d_pred p50/p90/p99/max "
          f"{tm['d_pred'].get('p50', 0):.1f}/{tm['d_pred'].get('p90', 0):.1f}/"
          f"{tm['d_pred'].get('p99', 0):.1f}/{tm['d_pred'].get('max', 0):.1f}px")
    return fm, tm


def main():
    ap = argparse.ArgumentParser(description="飞点诊断（逐帧预测 + 轨迹离群统计）")
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    ap.add_argument("--data-root", default="data/tennis_512x288/val/tracknetv1")
    ap.add_argument("--games", type=int, nargs="+", default=[8, 9, 10])
    ap.add_argument("--extra", action="append", default=[
        "event_test=data/tennis_512x288/val/261127",
        "gameset=data/tennis_512x288/val/gameset",
    ], help="附加验证集，格式 name=path，可重复")
    ap.add_argument("--halfpixel", action="store_true")
    ap.add_argument("--height", type=int, default=288, help="模型/数据输入高")
    ap.add_argument("--width", type=int, default=512, help="模型/数据输入宽")
    ap.add_argument("--tolerance", type=float, default=4.0)
    ap.add_argument("--jump-px", type=float, default=50.0,
                    help="相邻帧预测位移超过该值且远大于 GT 位移，记为飞点对")
    ap.add_argument("--jump-factor", type=float, default=3.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--dark-blur-kernel", type=int, default=11)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", nargs="+", default=None,
                    help="只评指定集合（主集名为 main_g<first>-<last>，extra 用其 name）")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--dump-preds", default=None,
                    help="把逐帧预测（不含统计）额外写到该 json，供后处理/可视化分析")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    main_ds = TrackNetDataset(_abs(args.data_root), games=tuple(args.games),
                              seq_len=3, height=args.height, width=args.width,
                              halfpixel=args.halfpixel)
    extras = []
    for spec in args.extra:
        name, sep, path = spec.partition("=")
        if not sep:
            raise SystemExit(f"--extra 格式应为 name=path，收到 {spec!r}")
        ds = WasbDataset(find_clips([_abs(path)]), seq_len=3, height=args.height,
                         width=args.width, halfpixel=args.halfpixel)
        if len(ds) == 0:
            raise SystemExit(f"extra 集 {name} 为空：{path}")
        extras.append((name, ds))

    results = []
    for path in args.ckpt:
        state = torch.load(path, map_location="cpu", weights_only=False)
        epoch = state.get("epoch")
        model = load_model("wasb_ft", path, device, weights=args.weights,
                           bn_eval=True, norm="imagenet")
        print(f"\n=== {path} (epoch {epoch}, weights={args.weights}) ===", flush=True)

        for ds in [main_ds, *(ds for _, ds in extras)]:
            ds.input_context = {5: 1, 7: 2}.get(model._frames_in, 0)
        per_set = {}
        per_set_recs = {}
        main_name = f"main_g{args.games[0]}-{args.games[-1]}"
        if args.only is None or main_name in args.only:
            per_set_recs[main_name] = collect_predictions(
                model, main_ds, main_name, device,
                normalize="imagenet", threshold=args.threshold, batch_size=args.batch,
                workers=args.workers, blur_kernel_size=args.dark_blur_kernel,
                progress=args.progress)
        for name, ds in extras:
            if args.only is not None and name not in args.only:
                continue
            per_set_recs[name] = collect_predictions(
                model, ds, name, device, normalize="rgb",
                threshold=args.threshold, batch_size=args.batch,
                workers=args.workers, blur_kernel_size=args.dark_blur_kernel,
                progress=args.progress)
        if not per_set_recs:
            raise SystemExit(f"--only {args.only} 没有匹配到任何集合")

        for name, recs in per_set_recs.items():
            fm, tm = _print_set(name, recs, args.tolerance, args.jump_px)
            per_set[name] = {"frame": fm, "temporal": tm}

        merged = [r for recs in per_set_recs.values() for r in recs]
        fm, tm = _print_set("merged", merged, args.tolerance, args.jump_px)
        sweep = threshold_sweep(merged, [0.5, 0.6, 0.7, 0.8, 0.9], jump_px=args.jump_px)
        print("  threshold sweep（合并集）：")
        for s in sweep:
            print(f"    thr {s['threshold']:.1f}  P {s['precision']:.4f} "
                  f"R {s['recall']:.4f} F1 {s['f1']:.4f} | FP1 {s['fp1']:4d} "
                  f"FP2 {s['fp2']:4d} FN {s['fn']:5d} | "
                  f"negFP {s['neg_fly_rate']*100:5.2f}% | 跳变 {s['jump_pairs']:4d} "
                  f"尖峰 {s['spike_frames']:4d} 孤立 {s['isolated_frames']:4d}")
        print("  最差 clip（FP1+FP2 最多）：")
        for w in tm["worst_clips"][:5]:
            print(f"    {w['clip']:40s} FP1 {w['fp1']:4d} FP2 {w['fp2']:3d} "
                  f"FN {w['fn']:4d} 跳变 {w['jumps']:3d}")

        results.append({
            "ckpt": str(path), "epoch": epoch, "weights": args.weights,
            "threshold": args.threshold, "tolerance": args.tolerance,
            "jump_px": args.jump_px, "sets": per_set,
            "merged": {"frame": fm, "temporal": tm, "threshold_sweep": sweep},
        })
        if args.dump_preds:
            dumped = [r for recs in per_set_recs.values() for r in recs]
            dp = Path(args.dump_preds)
            if len(args.ckpt) > 1:
                dp = dp.with_name(f"{dp.stem}_{Path(path).parent.name}{dp.suffix}")
            dp.parent.mkdir(parents=True, exist_ok=True)
            dp.write_text(json.dumps(dumped, ensure_ascii=False))
            print(f"preds -> {dp}", flush=True)
        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\njson -> {out}")


if __name__ == "__main__":
    main()
