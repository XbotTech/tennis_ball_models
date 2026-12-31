"""Cross-window fallback for the same physical frame on a three-output model."""
import math


def agreed_side(earlier, later, radius):
    """Return which side to use. Input is (decoded model-space point, full-map peak)."""
    if earlier is None or later is None or radius <= 0:
        return None
    a, b = earlier[0], later[0]
    if a is None or b is None or math.dist(a, b) > radius:
        return None
    return 0 if earlier[1] >= later[1] else 1


def center_metrics(records, radius, center=1):
    from ball_detect.evaluation.heatmap_metrics import BallMetrics, CandidateMetrics
    multi = bool(records and "candidates" in records[0])
    metric = CandidateMetrics if multi else BallMetrics
    raw, filled = metric(), metric()
    sides = {(r["clip"], r["frame"], r["j"]): (r["pred"], r["conf"])
             for r in records if r["j"] != center}
    for r in records:
        if r["j"] != center:
            continue
        pred = r["pred"]
        if multi:
            raw.add_candidates(r["candidates"], r["gt"], r["gt_vis"])
        else:
            raw.add(pred, pred is not None, r["gt"], r["gt_vis"])
        if pred is None and radius > 0:
            pair = [sides.get((r["clip"], r["frame"], j)) for j in (2, 0)]
            which = agreed_side(*pair, radius)
            if which is not None:
                pred = pair[which][0]
        if multi:
            points = r["candidates"] or ((pred,) if pred is not None else ())
            filled.add_candidates(points, r["gt"], r["gt_vis"])
        else:
            filled.add(pred, pred is not None, r["gt"], r["gt_vis"])
    return raw, filled
