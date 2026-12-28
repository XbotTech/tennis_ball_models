"""把 merged_20261010 的轨迹 + 事件转换成 rectifier 训练格式。

用于"专门训练落点附近拟合"：merged 的 gridtracknet / tracknetv1 坐标来自
原始数据集的 Label.csv（人工标注），事件来自人工 review，质量最好。

输出：
    <out>/<source>/<...>.csv     列: frame,x,y,vis,gt_x,gt_y,gt_vis,inpaint_mask,gt_status
    <out>/manifest.json          width=height=1.0（merged 坐标已归一化）

说明：
- merged 每条记录只有一条坐标轨，所以 x,y 和 gt_x,gt_y 用同一份。
- 训练时配合 `gt_input_prob: 1.0`（没有检测器预测轨）。
- `--label-root` 指向原始 clip 目录时，用 Label.csv 的 visibility 还原
  gt_vis；否则全部按可见处理。
- merged 的 labels: 1=bounce, 2=hit。写出的 gt_status 转成 tracknetv1 口径:
  1=hit, 2=bounce。

用法::

    .venv/bin/python -m ball_detect.tools.merged_to_rectifier \
        --merged /mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog_tcn/data/merged_20261010 \
        --out runs/tennis/rectifier_data/merged_bounce \
        --sources gridtracknet,tracknetv1 \
        --label-root data/tennis_512x288/train
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ball_detect.datasets.wasb import _find_label, _frame_idx


def _norm_key(source: str, clip: str) -> str:
    """统一成 'source/clip'（merged 的 clip 已带 source 前缀，WASB 的不带）。"""
    if clip.startswith(source + "/"):
        clip = clip[len(source) + 1:]
    return f"{source}/{clip}"


def load_visibility(clip_dir: Path, n: int) -> list[int] | None:
    label = _find_label(clip_dir)
    if label is None:
        return None
    vis = [1] * n
    with open(label, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            idx = _frame_idx(row["file name"])
            if 0 <= idx < n:
                try:
                    vis[idx] = 1 if int(row["visibility"]) >= 1 else 0
                except (TypeError, ValueError):
                    vis[idx] = 0
    return vis


def main():
    ap = argparse.ArgumentParser(description="merged_20261010 -> rectifier CSV")
    ap.add_argument("--merged", required=True, help="merged_20261010 目录或 records.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="gridtracknet,tracknetv1",
                    help="逗号分隔；默认只用人工标注轨迹的两个来源")
    ap.add_argument("--label-root", default=None,
                    help="原始 clip 根目录，逗号分隔可给多个（含 <source>/<clip>/Label.csv），"
                         "用于还原 gt_vis；找不到时该 clip 全部按可见处理")
    ap.add_argument("--event-types", default="bounce,hit")
    ap.add_argument("--min-frames", type=int, default=0)
    ap.add_argument("--wasb-manifest", default=None,
                    help="可选：现有 WASB dump 的 manifest；重叠 clip 会复制 "
                         "x,y,vis,inpaint_mask（用于真实输入轨 / 真实空洞）")
    args = ap.parse_args()

    merged = Path(args.merged)
    records = merged / "records.jsonl" if merged.is_dir() else merged
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    sources = {s.strip() for s in args.sources.split(",") if s.strip()}
    event_types = {s.strip() for s in args.event_types.split(",") if s.strip()}
    label_roots = ([Path(p.strip()) for p in args.label_root.split(",") if p.strip()]
                   if args.label_root else [])

    # 可选：从 WASB dump 复制真实预测轨 / 真实空洞
    wasb_map = {}
    if args.wasb_manifest:
        wpath = Path(args.wasb_manifest)
        wman = json.loads(wpath.read_text(encoding="utf-8"))
        for c in wman.get("clips", []):
            key = _norm_key(c["source"], c["clip"])
            rows = list(csv.DictReader(open(wpath.parent / c["csv"], newline="",
                                            encoding="utf-8")))
            wasb_map[key] = (c, rows)
        print(f"wasb manifest: {len(wasb_map)} clips loaded", flush=True)

    manifest = {"source_data": str(records), "clips": []}
    n_frames = 0
    n_events = 0
    n_vis_joined = 0
    n_wasb_joined = 0
    n_wasb_gaps = 0
    for line in records.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        video_id = rec["video_id"]
        source = rec["source"]
        if sources and source not in sources:
            continue
        feats = rec["features"]
        labels = rec["labels"]
        n = len(feats)
        if n < args.min_frames:
            continue
        n_frames += n

        vis = None
        for label_root in label_roots:
            vis = load_visibility(label_root / video_id, n)
            if vis is not None:
                n_vis_joined += 1
                break
        if vis is None:
            vis = [1] * n

        events = []
        for t, lab in enumerate(labels):
            if lab == 1:
                events.append({"frame": t, "type": "bounce"})
            elif lab == 2:
                events.append({"frame": t, "type": "hit"})
        events = [e for e in events if e["type"] in event_types]
        n_events += len(events)

        wasb = wasb_map.get(_norm_key(source, video_id))
        if wasb is not None and len(wasb[1]) != n:
            wasb = None
        if wasb is not None:
            n_wasb_joined += 1

        rel = Path(video_id).with_suffix(".csv")
        csv_path = out_root / rel
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "x", "y", "vis", "gt_x", "gt_y", "gt_vis",
                        "inpaint_mask", "gt_status"])
            for t in range(n):
                gx, gy = float(feats[t][0]), float(feats[t][1])
                visible = int(vis[t])
                if wasb is not None:
                    wr = wasb[1][t]
                    ww, wh = float(wasb[0]["width"]), float(wasb[0]["height"])
                    pred_vis = int(wr["vis"] or 0)
                    px = float(wr["x"]) / ww if pred_vis and wr["x"] else 0.0
                    py = float(wr["y"]) / wh if pred_vis and wr["y"] else 0.0
                    inpaint = int(wr["inpaint_mask"] or 0)
                    n_wasb_gaps += inpaint
                else:
                    px, py, pred_vis, inpaint = gx, gy, visible, 0
                # gt_status: tracknetv1 口径 1=hit, 2=bounce
                status = 2 if labels[t] == 1 else 1 if labels[t] == 2 else 0
                w.writerow([t, f"{px:.6f}", f"{py:.6f}", pred_vis,
                            f"{gx:.6f}" if visible else "0.000000",
                            f"{gy:.6f}" if visible else "0.000000",
                            visible, inpaint, status])

        entry = {"clip": video_id, "source": source,
                 "csv": str(rel), "width": 1.0, "height": 1.0, "frames": n}
        if events:
            entry["events"] = events
        manifest["clips"].append(entry)

    (out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(manifest['clips'])} clips, {n_frames} frames, "
          f"{n_events} events -> {out_root / 'manifest.json'}")
    print(f"  gt_vis joined from Label.csv: {n_vis_joined} clips")
    if args.wasb_manifest:
        print(f"  wasb pred/inpaint joined: {n_wasb_joined} clips, "
              f"{n_wasb_gaps} real gap frames")
    for s in sorted({c["source"] for c in manifest["clips"]}):
        cs = [c for c in manifest["clips"] if c["source"] == s]
        print(f"  {s}: {len(cs)} clips, {sum(len(c.get('events', [])) for c in cs)} events")


if __name__ == "__main__":
    main()
