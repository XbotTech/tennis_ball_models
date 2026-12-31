"""Deployment validation on the exact usable frame IDs of the sliding center baseline."""
from copy import copy
from pathlib import Path

from ball_detect.datasets.tracknet import _parse_frame_idx
from .heatmap_metrics import CandidateMetrics, merge_metrics

SELECTION = "nonoverlap_r4"


def make_windows(base, width, seen=None):
    """Group once, in time order. Reuse each dataset's RGB, letterbox and normalization."""
    if width not in (3, 5, 7) or base.seq_len != 3:
        raise ValueError("Expected a three-frame reference protocol and 3/5/7 equal inputs and outputs")
    if seen is None:
        seen = set()
    ds = copy(base)
    ds.seq_len = width
    ds.radius = width // 2
    ds.start = -ds.radius
    ds.input_context = 0
    ds._clips, ds._samples = [], []
    ds.real_count = 0
    ds.negative_count = 0

    def flush():
        if not run:
            return
        src = base._clips[run[0][0]]
        indices = [idx for _, idx in run]
        count = len(indices)
        indices += [indices[-1]] * (-count % width)
        chunk = dict(src)
        for key in ("frames", "labels"):
            chunk[key] = [src[key][i] for i in indices]
        chunk["usable"] = [i < count for i in range(len(indices))]
        ci = len(ds._clips)
        ds._clips.append(chunk)
        ds._samples.extend((ci, i + ds.radius) for i in range(0, count, width))
        ds.real_count += count
        ds.negative_count += sum(v < 1 for v, _, _ in chunk["labels"][:count])
        run.clear()

    run = []
    last_id = None
    for ci, idx in base._samples:
        clip = base._clips[ci]
        if clip.get("usable") is not None and not clip["usable"][idx]:
            flush()
            continue
        path = Path(clip["frames"][idx])
        fid = _parse_frame_idx(path)
        if fid < 0 or path in seen:
            raise ValueError(f"Missing frame number or duplicate validation frame: {path}")
        seen.add(path)
        if run and (run[-1] != (ci, idx - 1) or fid != last_id + 1):
            flush()
        run.append((ci, idx))
        last_id = fid
    flush()
    if not ds.real_count:
        raise ValueError("No usable reference frames")
    return ds


def localized(metrics):
    """Strict P/R/F1 at the requested radius, including wrong-location detections."""
    out = metrics.summary()
    visible = metrics.tp + metrics.fp1 + metrics.fn
    emitted = metrics.tp + metrics.fp1 + metrics.fp2
    out.update(frames=metrics.total, visible=visible, rmse=metrics.mde)
    for radius in (2, 4):
        tp = sum(d <= radius * radius for d in metrics.sq_errors)
        out[f"p{radius}"] = tp / max(1, emitted)
        out[f"f1_at_{radius}"] = 2 * tp / max(1, visible + emitted)
    if isinstance(metrics, CandidateMetrics):
        out["top1"] = localized(metrics.top1)
        # Trajectory diagnostics always operate on the original Top1, never GT-selected points.
        for k, v in out.items():
            if k.startswith("fly_") and k != "fly_source":
                out["top1"][k] = v
    return out


def summarize(windows, results, centers):
    if not windows or windows.keys() != results.keys() or windows.keys() != centers.keys():
        raise RuntimeError("Validation split mismatch")
    for name, ds in windows.items():
        for metric in (results[name], centers[name]):
            if (metric.total, metric.neg_frames) != (ds.real_count, ds.negative_count):
                raise RuntimeError(f"{name}: incomplete or duplicated validation frames")
    summary = localized(merge_metrics(list(results.values())))
    summary.update(windows=sum(map(len, windows.values())),
                   segments=sum(len(ds._clips) for ds in windows.values()))
    return summary


def eligible(summary, train):
    return (summary["visible"] > 0
            and summary["p4"] >= float(train.get("nonoverlap_min_precision", .98))
            and summary["neg_fp_rate"] <= float(train.get("nonoverlap_max_neg_fp_rate", .10)))
