"""在已保存的 WASB 微调 checkpoint 里，用「g8-10 + event_test + gameset」合并口径重选 best。

背景：某次训练跑完后新增了验证集（如 gameset），不想重训 20 epoch，只想在已存权重中
按训练时同一套口径重选。合并语义与 ``train_wasb.py`` 的 ``merge_metrics`` 完全一致：
TP/TN/FP1/FP2/FN 相加、sq_errors 拼接，不是各集合指标的简单平均。

评测口径与训练日志一致：DARK 解码（blur kernel 11）、protocol=all、BN eval、
主集 ImageNet 归一化；extra 集走 WasbDataset（内部已归一化，evaluate 传 rgb）。

用法（项目根目录）::

    python -m ball_detect.tools.reselect_wasb_best \
        --ckpt runs/tennis/xxx/best_f1.pt runs/tennis/xxx/last.pt \
        --device cuda:0 --json-out /tmp/reselect_best_f1.json

每个 checkpoint 单独跑一次即可；多个 ckpt 可并行（各占一张卡、各写一个 json）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ball_detect.datasets.tracknet import TrackNetDataset
from ball_detect.datasets.wasb import WasbDataset, find_clips
from ball_detect.evaluation.heatmap_eval import evaluate, load_model
from ball_detect.evaluation.heatmap_metrics import merge_metrics

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _abs(p: str) -> str:
    q = Path(p)
    return str(q if q.is_absolute() else _PROJECT_ROOT / q)


def build_datasets(args):
    """返回 (主集, [(name, dataset)])；主集走 TrackNetDataset，其余走 WasbDataset。"""
    main_ds = TrackNetDataset(
        _abs(args.data_root), games=tuple(args.games), seq_len=3,
        height=288, width=512, halfpixel=args.halfpixel)
    extras = []
    for spec in args.extra:
        # 格式 name=path
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--extra 格式应为 name=path，收到 {spec!r}")
        ds = WasbDataset(find_clips([_abs(path)]), seq_len=3,
                         height=288, width=512, halfpixel=args.halfpixel)
        if len(ds) == 0:
            raise SystemExit(f"extra 集 {name} 为空：{path}")
        extras.append((name, ds))
    return main_ds, extras


def main():
    ap = argparse.ArgumentParser(description="按 gameset 合并口径重选 WASB best checkpoint")
    ap.add_argument("--ckpt", nargs="+", required=True, help="一个或多个 checkpoint 路径")
    ap.add_argument("--data-root", default="data/tennis_512x288/val/tracknetv1",
                    help="主集 TrackNet 根目录")
    ap.add_argument("--games", type=int, nargs="+", default=[8, 9, 10])
    ap.add_argument("--extra", action="append", default=[
        "event_test=data/tennis_512x288/val/261127",
        "gameset=data/tennis_512x288/val/gameset",
    ], help="附加验证集，格式 name=path，可重复；默认 event_test + gameset")
    ap.add_argument("--halfpixel", action="store_true",
                    help="必须与训练一致；norv 系列权重不带该开关")
    ap.add_argument("--dark-blur-kernel", type=int, default=11)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--weights", default="ema", choices=["ema", "model"],
                    help="微调 ckpt 取哪套权重：ema（训练选模型的口径，无 EMA 的 ckpt "
                         "自动回退到 model）/ model（部署口径）")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fast-dark", action=argparse.BooleanOptionalAction, default=True,
                    help="GPU 批量 DARK 解码（默认开；--no-fast-dark 回退 CPU 逐帧）")
    ap.add_argument("--cudnn-benchmark", action="store_true",
                    help="开启与训练一致的 cudnn.benchmark=True + TF32，用于验证 batch 一致性")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--json-out", default=None, help="把单个 ckpt 的结果写成 json")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    main_ds, extras = build_datasets(args)
    print(f"device={device} main={len(main_ds)} "
          + " ".join(f"{n}={len(d)}" for n, d in extras), flush=True)

    results = []
    for path in args.ckpt:
        state = torch.load(path, map_location="cpu", weights_only=False)
        ckpt_epoch = state.get("epoch")
        model = load_model("wasb_ft", path, device, weights=args.weights, bn_eval=True,
                           norm="imagenet")
        for ds in [main_ds, *(ds for _, ds in extras)]:
            ds.input_context = {5: 1, 7: 2}.get(model._frames_in, 0)
        t0 = time.time()
        m_main = evaluate(model, main_ds, device, mode="dark", protocol="all",
                          threshold=args.threshold, batch_size=args.batch,
                          workers=args.workers, normalize="imagenet",
                          blur_kernel_size=args.dark_blur_kernel,
                          fast_dark=args.fast_dark,
                          progress=args.progress,
                          desc=f"{Path(path).name}:{Path(path).parent.name}")
        per_set = {f"main_g{args.games[0]}-{args.games[-1]}": m_main.summary()}
        metrics = [m_main]
        for name, ds in extras:
            m = evaluate(model, ds, device, mode="dark", protocol="all",
                         threshold=args.threshold, batch_size=args.batch,
                         workers=args.workers, normalize="rgb",
                         blur_kernel_size=args.dark_blur_kernel,
                         fast_dark=args.fast_dark,
                         progress=args.progress,
                         desc=f"{Path(path).name}:{name}")
            per_set[name] = m.summary()
            metrics.append(m)
        merged = merge_metrics(metrics).summary()

        rec = {"ckpt": str(path), "epoch": ckpt_epoch,
               "per_set": per_set, "merged": merged,
               "seconds": round(time.time() - t0, 1)}
        results.append(rec)
        print(f"\n[{Path(path).parent.name}/{Path(path).name}] epoch={ckpt_epoch} "
              f"({rec['seconds']}s)", flush=True)
        for k, s in per_set.items():
            print(f"  {k:12s} P {s['precision']:.4f} R {s['recall']:.4f} "
                  f"F1 {s['f1']:.4f} MDE {s['mde']:.2f}", flush=True)
        print(f"  {'merged':12s} P {merged['precision']:.4f} R {merged['recall']:.4f} "
              f"F1 {merged['f1']:.4f} MDE {merged['mde']:.2f}", flush=True)

        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results if len(results) > 1 else results[0],
                                  ensure_ascii=False, indent=2))
        print(f"\njson -> {out}", flush=True)


if __name__ == "__main__":
    main()
