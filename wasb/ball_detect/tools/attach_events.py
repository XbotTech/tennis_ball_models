"""把 merged_20261010 的逐帧事件标签写成 rectifier 的 events sidecar。

生成的 `events.json` 格式（供 `RectifierWindowDataset(events_file=...)` 使用）::

    {"gridtracknet/match88.csv": [{"frame": 123, "type": "bounce"}, ...], ...}

key 用 manifest 里的 `csv` 路径（含 `.csv`）。数据集会同时尝试
`csv`、`source/clip`、`clip` 三种 key。

匹配规则（按优先级）：
    1. `<source>/<clip>` 与 merged 的 video_id 完全相同     （gridtracknet 走这条）
    2. csv 路径去掉扩展名后与 video_id 相同
    3. tracknetv1 这类 clip 名跨 game 重复的：用 frames 长度消歧，仍不唯一则跳过

用法::

    .venv/bin/python -m ball_detect.tools.attach_events \
        --manifest runs/tennis/rectifier_data/wasb_preds_v5/manifest.json \
        --merged /mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog_tcn/data/merged_20261010
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_merged(path: Path):
    """返回 {video_id: [(frame, type), ...]}。"""
    if path.is_dir():
        records = path / "records.jsonl"
    else:
        records = path
    if not records.exists():
        raise FileNotFoundError(records)
    by_id = {}
    for line in records.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        events = []
        for frame, label in enumerate(rec["labels"]):
            if label == 1:
                events.append((frame, "bounce"))
            elif label == 2:
                events.append((frame, "hit"))
        by_id[rec["video_id"]] = events
    return by_id


def match_ids(clip, by_id, suffix_index):
    """返回 (video_id, reason) 或 (None, reason)。"""
    source = clip.get("source", "")
    name = clip.get("clip", "")
    csv_key = str(clip.get("csv", ""))
    csv_stem = csv_key[:-4] if csv_key.endswith(".csv") else csv_key

    for candidate in (f"{source}/{name}", csv_stem):
        if candidate in by_id:
            return candidate, "exact"

    # tracknetv1: clip 名只有 basename，靠 frames 长度在候选里消歧
    candidates = suffix_index.get(Path(name).name, [])
    if len(candidates) == 1:
        return candidates[0], "suffix"
    if len(candidates) > 1:
        same_len = [vid for vid in candidates if len(by_id[vid]) == int(clip.get("frames", -1))]
        if len(same_len) == 1:
            return same_len[0], "suffix+len"
    return None, "unmatched"


def main():
    ap = argparse.ArgumentParser(description="生成 rectifier events sidecar")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--merged", required=True, help="merged_20261010 目录或 records.jsonl")
    ap.add_argument("--out", default=None, help="默认写到 manifest 同目录 events.json")
    ap.add_argument("--event-types", default="bounce,hit",
                    help="逗号分隔，默认 bounce,hit")
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = load_merged(Path(args.merged))
    types = {t.strip() for t in args.event_types.split(",") if t.strip()}

    suffix_index = defaultdict(list)
    for vid in by_id:
        suffix_index[vid.split("/")[-1]].append(vid)

    out = {}
    stats = defaultdict(int)
    for clip in man.get("clips", []):
        vid, reason = match_ids(clip, by_id, suffix_index)
        if vid is None:
            stats[f"unmatched:{clip.get('source')}"] += 1
            continue
        events = [{"frame": f, "type": t} for f, t in by_id[vid] if t in types]
        if not events:
            stats[f"no_event:{clip.get('source')}"] += 1
            continue
        # 只保留落在 clip 帧数内的（帧数不一致时宁可丢掉）
        n = int(clip.get("frames", 0))
        events = [e for e in events if 0 <= e["frame"] < n]
        if not events:
            stats[f"out_of_range:{clip.get('source')}"] += 1
            continue
        out[str(clip["csv"])] = events
        stats[f"matched:{clip.get('source')}:{reason}"] += 1

    dst = Path(args.out) if args.out else manifest_path.parent / "events.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} clips -> {dst}")
    for key in sorted(stats):
        print(f"  {key}: {stats[key]}")


if __name__ == "__main__":
    main()
