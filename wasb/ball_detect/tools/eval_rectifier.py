"""在 rectifier 的**验证集 clip** 上对比 WASB 与「WASB + 轨迹修正」。

训练日志里的 masked MAE 只说明「窗口内被挖掉的帧拟合得好不好」，不能回答
上线后到底有没有用。这个工具按推理口径（``infer_heatmap --rectify``）回放：

  1. 用与 ``RectifierWindowDataset`` 相同的 clip 划分取 val clip（默认 10%，seed=0）；
  2. 空洞 mask 用 ``gap_mask``（<=max_gap 帧、球仍在画面内）；
  3. 三个变体逐帧对比：

     - ``v5``            : WASB 原始预测（空洞帧无预测）
     - ``v5+interp``     : 同一空洞用线性插值补（``fill_gaps`` 的基线）
     - ``v5+rectifier``  : ``rectify_sequence`` 滑窗修正（temporal ensemble，step=1）

  4. 指标分两层：全部帧（整体 P/R/F1）和**空洞帧**（真正被修正的帧）：
     - GT 可见的空洞帧：v5 是 FN，看修正后能否变成 TP（容差内）；
     - GT 不可见的空洞帧：修正会凭空造点，记为 FP2。

注意：CSV 里的 pred 由 v5 best_f1.pt 生成，val clip 只对 **rectifier** 是 held-out，
检测器本身可能见过这些视频（TrackNetV3 二阶段方案同样如此）。

用法::

    python -m ball_detect.tools.eval_rectifier \
        --manifest runs/tennis/rectifier_data/wasb_preds_v5/manifest.json \
        --rectifier-checkpoint runs/tennis/wasb_rectifier_seq16_v5/best.pt \
        --device cuda:4 \
        --json-out runs/tennis/rectifier_eval_val.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ball_detect.datasets.rectifier import RectifierWindowDataset
from ball_detect.gap_fill import fill_gaps, gap_mask
from ball_detect.evaluation.heatmap_metrics import BallMetrics
from ball_detect.models.rectifier import load_rectifier, rectify_sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

VARIANTS = ("v5", "v5+interp", "v5+rectifier")


def _abs(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else _PROJECT_ROOT / q


def _percentile(xs, q: float) -> float:
    return float(np.percentile(xs, q)) if xs else float("nan")


def _summarize(xs, tol4: float = 4.0, tol10: float = 10.0) -> dict:
    if not xs:
        return {"n": 0, "mean": None, "median": None, "p90": None,
                "within_4px": 0, "within_10px": 0}
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "within_4px": int((arr <= tol4).sum()),
        "within_10px": int((arr <= tol10).sum()),
    }


@torch.no_grad()
def synthetic_eval(model, clips, seq_len: int, device: str, samples_per_clip: int,
                   gap_min: int, gap_max: int, batch: int, seed: int) -> dict:
    """在 GT 可见帧上人为挖连续空洞，测纯重建能力（与真实空洞的稀有性无关）。

    每个样本取一个 16 帧窗口，窗口内一段连续帧被 mask；要求空洞两侧
    各至少有一个检测点，便于和线性插值正面对比。
    """
    rng = np.random.default_rng(seed)
    recs = []   # dict(coords_in, mask, gt, wh, gap_len, border_idx)
    for clip in clips:
        w, h = float(clip["width"]), float(clip["height"])
        n = int(clip["n"])
        # 注意：clip["pred"] / clip["gt"] 已经是按 width/height 归一化的坐标
        pred = clip["pred"].astype(np.float64)
        gt = clip["gt"].astype(np.float64)
        visp, gv = clip["vis_pred"], clip["gt_vis"]
        got = tries = 0
        while got < samples_per_clip and tries < samples_per_clip * 100:
            tries += 1
            Lg = int(rng.integers(gap_min, gap_max + 1))
            if n <= seq_len + Lg:
                break
            g0 = int(rng.integers(1, n - Lg))
            if not np.all(gv[g0:g0 + Lg] >= 1):
                continue
            if visp[g0 - 1] < 0.5 or visp[g0 + Lg] < 0.5:
                continue
            lo = max(0, g0 + Lg - seq_len)
            hi = min(g0, n - seq_len)
            if hi < lo:
                continue
            ws = int(rng.integers(lo, hi + 1))
            we = ws + seq_len
            if not np.any(visp[ws:g0] > 0.5) or not np.any(visp[g0 + Lg:we] > 0.5):
                continue
            m = np.zeros(seq_len, np.float32)
            m[g0 - ws:g0 + Lg - ws] = 1.0
            coords_in = np.zeros((seq_len, 2), np.float32)
            gt_w = np.zeros((seq_len, 2), np.float32)
            valid = np.zeros(seq_len, np.float32)
            for t in range(ws, we):
                k = t - ws
                if visp[t] >= 0.5 and m[k] == 0:
                    coords_in[k, 0] = pred[t, 0]
                    coords_in[k, 1] = pred[t, 1]
                    valid[k] = 1.0
                gt_w[k, 0] = gt[t, 0]
                gt_w[k, 1] = gt[t, 1]
            recs.append({"coords_in": coords_in, "mask": m, "gt": gt_w,
                         "valid": valid, "wh": (w, h), "gap_len": Lg})
            got += 1

    # 线性插值基线（用窗口内两侧最近的未 mask 检测点）
    interp = []
    for r in recs:
        m = r["mask"]; c = r["coords_in"]; valid = r["valid"]
        out = np.zeros_like(c)
        idx = np.where(m > 0)[0]
        ok = True
        for k in idx:
            left = next((jj for jj in range(k - 1, -1, -1)
                         if m[jj] == 0 and valid[jj] > 0), None)
            right = next((jj for jj in range(k + 1, len(m))
                          if m[jj] == 0 and valid[jj] > 0), None)
            if left is None or right is None:
                ok = False
                break
            a = (k - left) / (right - left)
            out[k] = c[left] * (1 - a) + c[right] * a
        interp.append(out if ok else None)

    dists = {"rect": [], "interp": []}
    by_len = {L: {"rect": [], "interp": []} for L in range(gap_min, gap_max + 1)}
    if not recs:
        return {"samples": 0}

    model.eval()
    for b0 in range(0, len(recs), batch):
        chunk = recs[b0:b0 + batch]
        ci = torch.from_numpy(np.stack([r["coords_in"] for r in chunk])).to(device)
        mm = torch.from_numpy(np.stack([r["mask"] for r in chunk])[:, :, None]).to(device)
        out = model(ci, mm).float().cpu().numpy()
        for j, r in enumerate(chunk):
            w, h = r["wh"]
            m = r["mask"]
            gt_px = np.stack([r["gt"][:, 0] * w, r["gt"][:, 1] * h], axis=1)
            rect_px = np.stack([out[j][:, 0] * w, out[j][:, 1] * h], axis=1)
            ip = interp[b0 + j]
            ip_px = (np.stack([ip[:, 0] * w, ip[:, 1] * h], axis=1)
                     if ip is not None else None)
            for k in np.where(m > 0)[0]:
                d_r = float(np.linalg.norm(rect_px[k] - gt_px[k]))
                dists["rect"].append(d_r)
                by_len[r["gap_len"]]["rect"].append(d_r)
                if ip_px is not None:
                    d_i = float(np.linalg.norm(ip_px[k] - gt_px[k]))
                    dists["interp"].append(d_i)
                    by_len[r["gap_len"]]["interp"].append(d_i)

    return {
        "samples": len(recs),
        "overall": {k: _summarize(v) for k, v in dists.items()},
        "by_gap_len": {
            str(L): {k: _summarize(v) for k, v in d.items()}
            for L, d in by_len.items() if d["rect"] or d["interp"]},
    }


def main():
    ap = argparse.ArgumentParser(description="对比 WASB / 线性插值 / rectifier（val clip）")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--rectifier-checkpoint", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train", "all"])
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=0, help="0=读取 checkpoint 里的 config")
    ap.add_argument("--max-gap", type=int, default=10,
                    help="与 infer_heatmap --rectify-max-gap 一致")
    ap.add_argument("--y-th", type=float, default=0.05,
                    help="与 infer_heatmap --rectify-y-th 一致")
    ap.add_argument("--tolerances", default="4,10,20",
                    help="逗号分隔的像素容差（BallMetrics 口径）")
    ap.add_argument("--synthetic-samples", type=int, default=0,
                    help="每个 val clip 的人造连续空洞样本数（0=关闭）")
    ap.add_argument("--synth-gap-min", type=int, default=2)
    ap.add_argument("--synth-gap-max", type=int, default=10)
    ap.add_argument("--synth-batch", type=int, default=256)
    ap.add_argument("--synth-seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    tolerances = [float(x) for x in args.tolerances.split(",") if x.strip()]

    ds = RectifierWindowDataset(
        _abs(args.manifest), split=args.split, seq_len=16, stride=16,
        mask_ratio=0.0, val_ratio=args.val_ratio, seed=args.seed,
        use_real_mask=True, augment_random_mask=False)
    model, rcfg = load_rectifier(args.rectifier_checkpoint, device)
    seq_len = int(args.seq_len or rcfg.get("seq_len", 16))

    clips = ds.clips
    print(f"split={args.split} clips={len(clips)} seq_len={seq_len} "
          f"max_gap={args.max_gap} y_th={args.y_th}", flush=True)

    # 累加器
    stats = {(v, t): BallMetrics(tolerance=t) for v in VARIANTS for t in tolerances}
    gap_stats = {(v, t): BallMetrics(tolerance=t) for v in VARIANTS for t in tolerances}
    dists = {v: [] for v in VARIANTS}
    n_frames = n_gap_frames = n_gap_gtvis = n_gap_gtinvis = 0
    filled = {v: 0 for v in VARIANTS}
    gap_lens = []

    for ci, clip in enumerate(clips):
        w, h = float(clip["width"]), float(clip["height"])
        n = int(clip["n"])
        pred_n = clip["pred"]
        vis_pred = clip["vis_pred"]
        gt_n = clip["gt"]
        gt_vis = clip["gt_vis"]

        preds = [None if vis_pred[i] < 0.5 else
                 (float(pred_n[i, 0]) * w, float(pred_n[i, 1]) * h) for i in range(n)]
        gts = [(float(gt_n[i, 0]) * w, float(gt_n[i, 1]) * h) for i in range(n)]
        gap = gap_mask(preds, args.max_gap, h, args.y_th)

        interp = fill_gaps(preds, max_gap=args.max_gap)
        # 只保留 mask 内的插值，保证与 rectifier 修的是同一批帧
        interp = [interp[t] if gap[t] else preds[t] for t in range(n)]
        rect = rectify_sequence(model, preds, gap, w, h, seq_len=seq_len,
                                device=device, step=1)

        variants = {"v5": preds, "v5+interp": interp, "v5+rectifier": rect}
        n_frames += n
        n_gap_frames += sum(gap)
        n_gap_gtvis += sum(1 for t in range(n) if gap[t] and gt_vis[t] >= 1)
        n_gap_gtinvis += sum(1 for t in range(n) if gap[t] and gt_vis[t] < 1)
        i = 0
        while i < n:
            if not gap[i]:
                i += 1
                continue
            j = i
            while j < n and gap[j]:
                j += 1
            gap_lens.append(j - i)
            i = j

        for v, ps in variants.items():
            filled[v] += sum(1 for t in range(n) if gap[t] and ps[t] is not None)
            for t in range(n):
                has_gt = gt_vis[t] >= 1
                p = ps[t]
                for tol in tolerances:
                    stats[(v, tol)].add(p, p is not None,
                                        gts[t] if has_gt else None, has_gt)
                    if gap[t]:
                        gap_stats[(v, tol)].add(p, p is not None,
                                                gts[t] if has_gt else None, has_gt)
                if gap[t] and has_gt and p is not None:
                    dists[v].append(math.dist(p, gts[t]))

        if (ci + 1) % 10 == 0:
            print(f"  {ci+1}/{len(clips)} clips, {n_frames} frames", flush=True)

    print(f"\nframes={n_frames} gap_frames={n_gap_frames} "
          f"(gt_vis={n_gap_gtvis}, gt_invis={n_gap_gtinvis}) gaps={len(gap_lens)} "
          f"gap_len p50={_percentile(gap_lens, 50):.1f} p90={_percentile(gap_lens, 90):.1f} "
          f"max={max(gap_lens) if gap_lens else 0}")

    result = {
        "manifest": str(args.manifest),
        "split": args.split,
        "clips": len(clips),
        "seq_len": seq_len,
        "max_gap": args.max_gap,
        "y_th": args.y_th,
        "frames": n_frames,
        "gap_frames": n_gap_frames,
        "gap_gt_visible": n_gap_gtvis,
        "gap_gt_invisible": n_gap_gtinvis,
        "gaps": len(gap_lens),
        "gap_len_p50": _percentile(gap_lens, 50),
        "gap_len_p90": _percentile(gap_lens, 90),
        "gap_len_max": max(gap_lens) if gap_lens else 0,
        "variants": {},
    }

    for v in VARIANTS:
        result["variants"][v] = {
            "filled_gap_frames": filled[v],
            "distance_px": {
                "mean": float(np.mean(dists[v])) if dists[v] else None,
                "median": _percentile(dists[v], 50),
                "p90": _percentile(dists[v], 90),
                "n": len(dists[v]),
            },
            "overall": {str(t): stats[(v, t)].summary() for t in tolerances},
            "gap": {str(t): gap_stats[(v, t)].summary() for t in tolerances},
        }

    # ---- 打印 ----
    print("\n== 全部帧 ==")
    for v in VARIANTS:
        r = result["variants"][v]
        print(f"[{v}] filled_gap={r['filled_gap_frames']}/{n_gap_frames}  "
              f"gap dist px mean/median/p90="
              f"{r['distance_px']['mean'] if r['distance_px']['mean'] is not None else float('nan'):.2f}/"
              f"{r['distance_px']['median']:.2f}/{r['distance_px']['p90']:.2f}")
        for t in tolerances:
            s = r["overall"][str(t)]
            print(f"    tol={t:>4.0f}px  P={s['precision']:.4f} R={s['recall']:.4f} "
                  f"F1={s['f1']:.4f} MDE={s['mde']:.3f}  "
                  f"TP={s['tp']} FP1={s['fp1']} FP2={s['fp2']} FN={s['fn']}")

    print("\n== 仅空洞帧（真正被修正的帧） ==")
    for v in VARIANTS:
        r = result["variants"][v]
        for t in tolerances:
            s = r["gap"][str(t)]
            print(f"[{v}] tol={t:>4.0f}px  P={s['precision']:.4f} R={s['recall']:.4f} "
                  f"F1={s['f1']:.4f} MDE={s['mde']:.3f}  "
                  f"TP={s['tp']} FP1={s['fp1']} FP2={s['fp2']} FN={s['fn']}")

    if args.synthetic_samples > 0:
        synth = synthetic_eval(model, clips, seq_len, device,
                               args.synthetic_samples, args.synth_gap_min,
                               args.synth_gap_max, args.synth_batch,
                               args.synth_seed)
        result["synthetic"] = synth
        print("\n== 人造连续空洞重建（GT 可见帧上挖洞，按 gap 长度分层） ==")
        print(f"samples={synth.get('samples', 0)}")
        rows = [("overall", synth.get("overall", {}))]
        rows += list(synth.get("by_gap_len", {}).items())
        for name, d in rows:
            r, i = d.get("rect", {}), d.get("interp", {})
            if not r.get("n"):
                continue
            print(f"  gap={name:>7}  n={r['n']:>5}  "
                  f"interp mean/med/p90={i['mean']:.2f}/{i['median']:.2f}/{i['p90']:.2f} "
                  f"<=4px {i['within_4px']}/{i['n']} <=10px {i['within_10px']}/{i['n']}  |  "
                  f"rect mean/med/p90={r['mean']:.2f}/{r['median']:.2f}/{r['p90']:.2f} "
                  f"<=4px {r['within_4px']}/{r['n']} <=10px {r['within_10px']}/{r['n']}")

    if args.json_out:
        out = _abs(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        print(f"\njson -> {out}")


if __name__ == "__main__":
    main()
