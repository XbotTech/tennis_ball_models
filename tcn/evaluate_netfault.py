"""Check legacy decoder parity and score annotated terminal shots after full fusion."""

import argparse
import json
from pathlib import Path

import numpy as np

from infer import decode, load_model
from models import joint_tcn, p3b
from models.net_geometry import inputs, point_table, uses_net, uses_posts
from netfault_features import ROOT, base_path


def evaluate(data, run, cuda):
    old, trees = load_model(base_path(data), cuda)
    new, _ = load_model(run / "joint4_net_fault.onnx", cuda)
    threshold = joint_tcn.NET_FAULT_THRESHOLD
    rows = json.loads((data / "val_labels.json").read_bytes())
    index = json.loads((data / "val_index.json").read_bytes())
    x = np.load(
        data / "cache/experiments/20261223_luna_joint_review/val_input.npy",
        mmap_mode="r",
    )
    counts = np.zeros(5, dtype=int)
    maxdiff = np.zeros(3)
    offset = 0
    results = {}
    posts = uses_posts(new)
    if posts:
        profiles = json.loads((run.parent / "posts.json").read_bytes())["videos"]
        table = {k: np.array(a["points"], np.float32) for k, a in profiles.items()}
    else:
        table = point_table(data) if uses_net(new) else {}
    for v, (n, starts) in index.items():
        xyv = np.zeros((n, 3), np.float32)
        merged = np.zeros((n, 11), np.float32)
        legacy = np.zeros((n, 10), np.float32)
        norm = np.zeros((n, 1), np.float32)
        for i in range(0, len(starts), 64):
            stamps = starts[i : i + 64]
            a = x[offset + i : offset + i + len(stamps)]
            before = old.run(None, {"tracks": a})
            s, y, m = new.run(
                ["scores", "xyz", "motion_hit"], inputs(a, new, table.get(v))
            )
            pred = np.concatenate((s[:, :, :6], y, m, s[:, :, 6:]), 2)
            baseline = np.concatenate(before, 2)
            maxdiff = np.maximum(
                maxdiff,
                [
                    abs(j - k).max()
                    for j, k in zip(before, (s[:, :, :6], y, m), strict=True)
                ],
            )
            for t, tr, full, orig in zip(stamps, a, pred, baseline, strict=True):
                length = min(256, n - t)
                sl = slice(t, t + length)
                xyv[sl] = tr[:length][:, [0, 1, 12]]
                merged[sl] += full[:length] * p3b.WEIGHT[:length]
                legacy[sl] += orig[:length] * p3b.WEIGHT[:length]
                norm[sl] += p3b.WEIGHT[:length]
        assert norm.min() > 0
        merged /= norm
        legacy /= norm
        xyv[xyv[:, 2] == 0, :2] = 0
        calibrated = bool(x[offset, 0, 4:12].any())
        offset += len(starts)
        scores = np.column_stack(
            (joint_tcn.motion_scores(merged[:, :10], calibrated), merged[:, 10])
        )
        result = decode(
            scores,
            merged[:, 6:9],
            xyv,
            trees,
            False,
            threshold,
            posts=table[v] if posts else None,
        )
        reference = decode(
            joint_tcn.motion_scores(legacy, calibrated),
            legacy[:, 6:9],
            xyv,
            trees,
            False,
        )
        assert reference["rallies"] == result["rallies"]

        def signature(r):
            return [
                (e["event"], e["frame_index"], e.get("is_volley"), e["is_serve"])
                for e in r["events"]
            ]

        assert signature(reference) == signature(result), v
        faults = result["net_faults"]
        results[v] = faults
        known = [r for r in rows if r["video_id"] == v and r["net_fault"] is not None]
        # Score only audited / assigned intervals. Never infer a negative from absence of labels.
        truth = [r["net_fault_frame"] for r in known if r["net_fault"]]
        preds = [f["frame_index"] for f in faults]
        unused = set(preds)
        tp = 0
        for t in sorted(truth):
            ok = [p for p in unused if abs(p - t) <= 5]
            if ok:
                unused.remove(min(ok, key=lambda p: (abs(p - t), p)))
                tp += 1
        fp = sum(any(r["first"] <= p <= r["last"] for r in known) for p in unused)
        counts += [tp, fp, len(truth) - tp, len(unused) - fp, len(result["events"])]
        print(offset, v, len(faults), counts.tolist(), maxdiff.tolist(), flush=True)
    assert offset == len(x) and max(maxdiff) < 1e-5
    tp, fp, fn, unscored, events = map(int, counts)
    report = {
        "threshold": threshold,
        "decoder": "independent_peaks_spatial" if posts else "independent_peaks",
        "net_fault_merge": "second_peak",
        "predictions": tp + fp + unscored,
        "windows": offset,
        "videos": len(index),
        "legacy_max_delta": maxdiff.tolist(),
        "same_events": events,
        "tp": tp,
        "fp_in_known_intervals": fp,
        "fn": fn,
        "unscored_predictions": unscored,
        "recall": tp / max(tp + fn, 1),
        "precision_on_known": tp / max(tp + fp, 1),
        "f1_on_known": 2 * tp / max(2 * tp + fp + fn, 1),
    }
    print(report)
    (run / "val_replay.json").write_text(
        json.dumps(
            {"summary": report, "predictions": results}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    evaluate(args.data, args.run, args.cuda)
