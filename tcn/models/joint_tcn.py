"""Shared A_G feature construction, window inference and metric conversion."""

import numpy as np

from models.net_geometry import inputs, temporal_net, visibility_gate
from models.p3b import WEIGHT

MODEL_TYPE = "Bridge-A_G"
NET_FAULT_THRESHOLD = 0.85
CHANNELS = "x,y,dx,dy,c0x,c0y,c1x,c1y,c2x,c2y,c3x,c3y,vis"


def features(x, corners):
    """Interpolate XY in the available history, preserving the original mask."""
    valid = x[:, 2] > 0
    keep = np.flatnonzero(valid)
    t = np.arange(len(x))
    xy = np.zeros((len(x), 2))
    if len(keep):
        for j in range(2):
            xy[:, j] = np.interp(t, keep, x[keep, j])
    # Missing calibration: keep event inference, never publish metric outputs.
    c = np.zeros(8) if corners is None else np.asarray(corners)
    if (
        c.shape not in ((8,), (4, 2), (len(x), 8), (len(x), 4, 2))
        or not np.isfinite(c).all()
    ):
        raise ValueError("Expected four finite court corners, static or per frame")
    c = np.broadcast_to(c.reshape(-1, 8), (len(x), 8))
    dx = np.diff(xy, axis=0, prepend=xy[:1])
    return np.c_[xy, dx, c, valid].astype(np.float32)


def has_motion(session):
    return hasattr(session, "get_outputs") and any(
        item.name == "motion_hit" for item in session.get_outputs()
    )


def motion_scores(merged, calibrated):
    """Re-score after window fusion. Use at most 15 future frames, within the live guard."""
    from scipy.ndimage import maximum_filter1d

    scores = merged[:, :6].copy()
    if not calibrated or merged.shape[1] == 9 or len(merged) < 2:
        return scores

    def peak(values, radius):
        return maximum_filter1d(values, 2 * radius + 1, mode="nearest")

    bounce, hit, _, _, volley, inside, _, height, depth, motion = merged.T
    padded = np.pad(depth, 7, mode="edge")
    before = depth - padded[:-14]
    after = padded[14:] - depth
    turn = peak(np.abs(before - after), 4)
    local = hit == peak(hit, 4)
    evidence = peak(motion, 4)
    weak = (peak(hit, 12) < 0.6) & (peak(inside, 3) > 0.7)
    # Net volleys often have a strong conditional class but a weak hit peak.
    volley_peak = weak & local & (volley > 0.99)
    high = (
        (np.abs(depth) < 5)
        & (height > 1.15)
        & (hit > 0.1)
        & (evidence > 0.4)
        & (turn > 1.6)
    )
    low = (np.abs(depth) < 9) & (hit > 0.35) & (evidence > 0.95) & (turn > 2)
    # A deep reversal above the surface can be confused with a terminal bounce.
    reversal = (depth > 8) & (before > 2) & (after < -1) & (height > 0.4)
    far = (
        weak
        & reversal
        & (motion > 0.9)
        & (volley < 0.84)
        & (bounce > 0.65)
        & (bounce == peak(bounce, 5))
    )
    promote = (volley_peak & (high | low)) | far
    # Blend soft evidence at existing far-end peaks without moving their frames.
    away = (depth > 5) & local
    strong = away & (hit > 0.35) & (motion > 0.8) & (before > 1) & (after < 0)
    uncertain = (
        away
        & (volley < 0.84)
        & (inside > 0.30)
        & (inside < 0.80)
        & (evidence > 0.7)
        & (hit > 0.25)
    )
    h = hit + 0.25 * np.maximum(motion - hit, 0) * strong
    h = np.where(uncertain, np.maximum(h, hit + 0.30 * (evidence - hit)), h)
    scores[:, 1] = np.where(promote, 0.8 + 0.15 * motion, h)
    scores[:, 0] *= 1 - 0.65 * peak(promote.astype(np.float32), 3)
    return scores


def windows(session, tracks, starts, net_points=None, gate=None):
    idx = np.minimum(np.asarray(starts)[:, None] + np.arange(256), len(tracks) - 1)
    names = ["scores", "xyz"] + (["motion_hit"] if has_motion(session) else [])
    if temporal_net(session) and np.ndim(net_points) == 2:
        if len(net_points) != len(tracks):
            raise ValueError(
                "Expected per-frame post coordinates for every track frame"
            )
        net_points = np.asarray(net_points)[idx]
    outputs = session.run(
        names,
        inputs(tracks[idx], session, net_points, None if gate is None else gate[idx]),
    )
    scores, xyz = outputs[:2]
    if scores.shape not in (
        (len(starts), 256, 6),
        (len(starts), 256, 7),
    ) or xyz.shape != (len(starts), 256, 3):
        raise ValueError("Unexpected A_G output dimensions")
    # Keep established xyz and motion offsets even with the optional fault score.
    out = np.concatenate([scores[:, :, :6], *outputs[1:], scores[:, :, 6:]], axis=2)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite A_G predictions")
    return out


def predict(session, x, corners, progress=None, *, net_points=None, observed=None):
    if not len(x):
        raise ValueError("Empty track")
    tracks = features(x, corners)
    # Determine full gaps before slicing windows, including gaps crossing a boundary.
    gate = visibility_gate(x[:, 2], observed)
    if np.ndim(net_points) == 2 and not temporal_net(session):
        raise ValueError("Per-frame net points require a temporal net_points input")
    last = max(0, len(x) - 256)
    starts = np.unique(np.r_[np.arange(0, last + 1, 16), last])
    sums = None
    norm = np.zeros((len(x), 1), np.float32)
    batch_size = 96 if temporal_net(session) else 32
    for offset in range(0, len(starts), batch_size):
        batch = starts[offset : offset + batch_size]
        raw = windows(session, tracks, batch, net_points, gate)
        if sums is None:
            sums = np.zeros((len(x), raw.shape[2]), np.float32)
        for t, item in zip(batch, raw):
            n = min(256, len(x) - t)
            sums[t : t + n] += item[:n] * WEIGHT[:n]
            norm[t : t + n] += WEIGHT[:n]
        if progress:
            progress(offset + len(batch), len(starts))
    fused = sums / norm
    legacy = 10 if has_motion(session) else 9
    scores = motion_scores(fused[:, :legacy], corners is not None)
    if fused.shape[1] > legacy:
        scores = np.column_stack([scores, fused[:, legacy]])
    return scores, fused[:, 6:9]


def net_fault_peaks(probabilities, threshold=NET_FAULT_THRESHOLD):
    """Decode local maxima after window blending, including clip edges."""
    from scipy.signal import find_peaks

    if not 0 < threshold < 1:
        raise ValueError("Expected a probability threshold between zero and one")
    padded = np.r_[-np.inf, probabilities, -np.inf]
    return find_peaks(padded, height=threshold, distance=10)[0] - 1
