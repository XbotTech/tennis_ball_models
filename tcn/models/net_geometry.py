"""Fixed camera, two upper tape keypoints over 15/16. The old backbone still gets 13 values."""

import json

import numpy as np


def encode(points, size):
    if points is None:
        return np.zeros(5, np.float32)
    size = np.asarray(size, dtype=float)
    points = np.asarray(points, dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or min(size) <= 0:
        raise ValueError("Expected a positive [width, height]")
    if (
        points.shape != (2, 2)
        or not np.isfinite(points).all()
        or not np.all(np.diff(points[:, 0]) > 0)
    ):
        raise ValueError("Expected two finite upper tape points from left to right")
    return np.r_[(points / size).flatten(), 1].astype(np.float32)


def point_table(data):
    profiles = json.loads((data / "net_points.json").read_text())
    return {k: encode(v.get("net_points"), v.get("size")) for k, v in profiles.items()}


def for_samples(data, split, samples):
    table = point_table(data)
    video = {
        r["id"]: r["video_id"]
        for r in json.loads((data / f"{split}_labels.json").read_text())
    }
    return np.stack([table[video[k]] for k in samples["id"]])


def uses_net(session):
    return hasattr(session, "get_inputs") and any(
        i.name == "net_points" for i in session.get_inputs()
    )


def uses_posts(session):
    return uses_net(session) and any(
        i.name == "net_points" and i.shape[-1] == 9 for i in session.get_inputs()
    )


def encode_posts(tops, feet, size):
    """Court18 physical post tops 17/18, optional feet 15/16, valid flag."""
    if tops is None:
        return np.zeros(9, np.float32)
    hi = encode(tops, size)[:4]
    low = np.zeros(4, np.float32) if feet is None else encode(feet, size)[:4]
    if feet is not None and np.any(low[1::2] <= hi[1::2]):
        raise ValueError("Post feet must be below their tops")
    return np.r_[hi, low, 1].astype(np.float32)


def spatial_check(faults, obs, posts):
    """After independent peak detection, reject clear misses above the tape only."""
    if posts is None or not posts[-1]:
        return faults
    lx, ly, rx, ry = posts[:4]
    if rx - lx < 0.1:
        return faults
    keep = []
    for e in faults:
        t = e["frame_index"]
        x, y, visible = obs[max(0, t - 2) : t + 3, :3].T
        valid = (visible > 0) & (x >= lx) & (x <= rx)
        top = ly + (x - lx) * (ry - ly) / (rx - lx)
        if not valid.any() or np.any(y[valid] >= top[valid] - 0.02):
            keep.append(e)
    return keep


def visibility_gate(present, observed, min_gap=10):
    """Mask long runs of reconstructed centers only for the net branch."""
    present = np.asarray(present)
    if observed is None:
        return np.ones(len(present), np.float32)
    observed = np.asarray(observed)
    if (
        present.ndim != 1
        or observed.shape != present.shape
        or min_gap < 1
        or not np.isin(observed, [0, 1]).all()
        or not np.isin(present, [0, 1]).all()
    ):
        raise ValueError("Expected one binary observation flag per frame")
    missing = present.astype(bool) & ~observed.astype(bool)
    edges = np.diff(np.r_[0, missing, 0])
    gate = np.ones(len(present), np.float32)
    for start, stop in zip(
        np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
    ):
        if stop - start >= min_gap:
            gate[start:stop] = 0
    return gate


def temporal_net(session):
    return hasattr(session, "get_inputs") and any(
        i.name == "net_points" and len(i.shape) == 3 for i in session.get_inputs()
    )


def inputs(tracks, session, points=None, gate=None):
    """Adapt a batch to original, static-post and per-frame Joint4 graphs."""
    feed = {"tracks": tracks}
    if not hasattr(session, "get_inputs"):
        return feed
    for node in session.get_inputs():
        if node.name == "net_points":
            width = node.shape[-1]
            if width not in (5, 9) or len(node.shape) not in (2, 3):
                raise ValueError(f"Unsupported net_points shape {node.shape}")
            shape = (*tracks.shape[: len(node.shape) - 1], width)
            values = np.zeros(width, np.float32) if points is None else points
            feed[node.name] = np.ascontiguousarray(
                np.broadcast_to(values, shape), dtype=np.float32
            )
        elif node.name == "net_vis_gate":
            values = (
                np.ones(tracks.shape[:2], np.float32)
                if gate is None
                else np.asarray(gate)
            )
            if values.shape != tracks.shape[:2] or not np.isin(values, [0, 1]).all():
                raise ValueError("Expected a binary visibility gate per window frame")
            feed[node.name] = np.ascontiguousarray(values, dtype=np.float32)
    return feed
