"""Offline Joint4 inference on a single continuous 30 fps shot."""

import argparse
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np

from base import session
from models import joint_tcn, net_geometry, p3b
from paths import INFERENCE_MODEL, FEATURES


def load_model(path, cuda=False):
    if cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
    net = session(path, cuda)
    meta = net.get_modelmeta().custom_metadata_map
    if (
        meta.get("model_type") != joint_tcn.MODEL_TYPE
        or meta.get("input_order") != joint_tcn.CHANNELS
    ):
        raise ValueError("Not a Joint4 graph")
    return net, [p3b.Forest(tree) for tree in json.loads(meta["rankers"])]


def read(path, *, with_net=False, with_posts=False, with_observed=False):
    def pack(x, corners, posts=None, observed=None):
        pair = (x, corners)
        if with_net:
            pair += (posts,)
        if with_observed:
            return x, corners, posts, observed
        return pair

    if path is None:
        with np.load(FEATURES / "clip.npz") as clip:
            return pack(clip["x"], clip["tracks"][0, 0, 4:12])
    obj = json.loads(path.read_bytes())
    if obj.get("fps") != 30:
        raise ValueError("Resample input to 30 fps first")
    size = np.array(obj["size"], dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or size.min() <= 0:
        raise ValueError("Invalid image size")
    if not obj["points"]:
        raise ValueError("Empty track")
    x = p3b.trajectories(obj["points"], size)
    net = None
    if with_posts:
        tops, feet = obj.get("net_points"), obj.get("net_feet")

        def temporal(a):
            return a is not None and (
                len(a) != 2
                or any(row is None or (row and isinstance(row[0], list)) for row in a)
            )

        def rows(a):
            if not temporal(a):
                return [a] * len(x)
            if len(a) != len(x):
                raise ValueError("Expected one pair of post coordinates per frame")
            return a

        if temporal(tops) or temporal(feet):
            net = np.stack(
                [
                    net_geometry.encode_posts(t, f, size)
                    for t, f in zip(rows(tops), rows(feet), strict=True)
                ]
            )
        else:
            net = net_geometry.encode_posts(tops, feet, size)
    elif with_net:
        net = net_geometry.encode(obj.get("net_points"), size)
    c = obj.get("corners")
    if c is None:
        return pack(x, None, net, obj.get("observed"))
    corners = np.asarray(c, dtype=float)
    if corners.shape not in ((4, 2), (len(x), 4, 2)) or not np.isfinite(corners).all():
        raise ValueError("Expected four calibrated pixel pairs, static or per frame")
    corners = corners / size
    u, v = corners[..., 0], corners[..., 1]
    if np.any(
        np.abs(
            np.sum(u * np.roll(v, -1, axis=-1) - v * np.roll(u, -1, axis=-1), axis=-1)
        )
        < 1e-6
    ):
        raise ValueError("Degenerate court")
    return pack(x, corners.reshape(*corners.shape[:-2], 8), net, obj.get("observed"))


def _merge_net_faults(faults, prob):
    """Pair consecutive accepted peaks once at 30 fps, retaining the second record."""
    merged = []
    i = 0
    while i < len(faults):
        if i + 1 < len(faults):
            first = faults[i]["frame_index"]
            second = faults[i + 1]["frame_index"]
            if second - first <= 15 and np.min(prob[first : second + 1]) >= 0.5:
                # Do not chain a third peak onto an already merged pair.
                i += 1
        merged.append(faults[i])
        i += 1
    return merged


NET_FAULT_EXTENSION_FRAMES = 30  # 1 s on the Joint4 30 fps timeline


def _filter_net_faults_by_rally(faults, timeline):
    """Keep in-rally peaks and allow a late contact only on an unresolved last shot."""
    last_hits = {}
    for event in timeline:
        bounds = event["p3_start"], event["p3_end"]
        last_hits.setdefault(bounds, bounds[0])
        if event["event"] == "hit":
            last_hits[bounds] = event["frame_index"]

    # Use only accepted peaks, after spatial filtering and second-peak merging.
    # An earlier shot's peak must not close the final shot's extension.
    frames = [fault["frame_index"] for fault in faults]
    keep = set()
    for (start, end), last_hit in last_hits.items():
        right = bisect_right(frames, end)
        if bisect_left(frames, last_hit) == right:
            right = bisect_right(frames, end + NET_FAULT_EXTENSION_FRAMES)
        keep.update(range(bisect_left(frames, start), right))
    return [fault for i, fault in enumerate(faults) if i in keep]


def decode_net_faults(
    prob,
    threshold=joint_tcn.NET_FAULT_THRESHOLD,
    events=None,
    *,
    obs=None,
    posts=None,
    keep_duplicates=False,
):
    """Filter global peaks by geometry, merging and the decoded rally windows.

    Omitting events permits standalone peak analysis. An explicitly empty
    event list means the decoder found no rallies and permits no net faults.
    """
    peaks = joint_tcn.net_fault_peaks(prob, threshold)
    timeline = sorted(() if events is None else events, key=lambda e: e["frame_index"])
    cursor = 0
    start = end = hit = None
    faults = []
    for peak in peaks:
        t = int(peak)
        while cursor < len(timeline) and timeline[cursor]["frame_index"] <= t:
            event = timeline[cursor]
            if (start, end) != (event["p3_start"], event["p3_end"]):
                start, end, hit = event["p3_start"], event["p3_end"], None
            if event["event"] == "hit":
                hit = event["frame_index"]
            cursor += 1
        inside = start is not None and start <= t <= end
        faults.append(
            {
                "event": "net_fault",
                "frame_index": t,
                "score": float(prob[t]),
                "hit_frame": hit if inside else None,
                "p3_start": start if inside else None,
                "p3_end": end if inside else None,
            }
        )
    if posts is not None:
        posts = np.asarray(posts)
        if posts.ndim == 2:
            faults = [
                e
                for e in faults
                if net_geometry.spatial_check([e], obs, posts[e["frame_index"]])
            ]
        else:
            faults = net_geometry.spatial_check(faults, obs, posts)
    if not keep_duplicates:
        faults = _merge_net_faults(faults, prob)
    if events is None:
        return faults
    return _filter_net_faults_by_rally(faults, timeline)


def decode(scores, xyz, x, trees, calibrated, net_fault_threshold=None, *, posts=None):
    _, events = p3b.decode(scores[:, :6], x, trees, joint=True)
    bounds = sorted({(e["p3_start"], e["p3_end"]) for e in events})
    for e in events:
        e["is_serve"] = e["event"] == "hit" and e["frame_index"] == e["p3_start"]
    result = dict(fps=30, frames=len(x), rallies=bounds, events=events)
    if scores.shape[1] == 7:
        # A contact may be later than the original end. Do not edit existing rallies.
        if net_fault_threshold is None:
            net_fault_threshold = joint_tcn.NET_FAULT_THRESHOLD
        prob = scores[:, 6]
        result["net_fault_threshold"] = net_fault_threshold
        result["net_faults"] = decode_net_faults(
            prob, net_fault_threshold, events, obs=x, posts=posts
        )
    if calibrated:
        result["xyz_m"] = np.column_stack(
            (xyz[:, 0] + 10.97 / 2, 23.77 / 2 - xyz[:, 2], xyz[:, 1])
        ).tolist()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--example", action="store_true", help="Use server-side clip.npz"
    )
    inputs.add_argument(
        "--input",
        type=Path,
        help="JSON containing fps, size, points, optional observed mask, corners, net_points (17/18) and net_feet (15/16 for Court18)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--model",
        type=Path,
        default=INFERENCE_MODEL,
        help="Joint4 ONNX (default: P0 with net-fault detection)",
    )
    p.add_argument("--cuda", action="store_true")
    a = p.parse_args()
    if not a.model.is_file():
        p.error(f"Missing ONNX model {a.model}. Set TCN_EVENT_MODEL or pass --model.")
    net, trees = load_model(a.model, a.cuda)
    x, corners, points, observed = read(
        a.input,
        with_net=net_geometry.uses_net(net),
        with_posts=net_geometry.uses_posts(net),
        with_observed=True,
    )
    if len(x) < 1:
        raise ValueError("Empty track")
    scores, xyz = joint_tcn.predict(
        net,
        x,
        corners,
        net_points=points,
        observed=observed,
    )
    result = decode(
        scores,
        xyz,
        x,
        trees,
        corners is not None,
        posts=points if net_geometry.uses_posts(net) else None,
    )
    if net_geometry.uses_net(net):
        result["net_points_used"] = bool(points is not None and np.any(points[..., -1]))
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False)
    print(
        len(x),
        "frames",
        len(result["events"]),
        "events",
        len(result["rallies"]),
        "rallies",
        *([len(result["net_faults"]), "net faults"] if "net_faults" in result else []),
        a.out,
    )


if __name__ == "__main__":
    main()
