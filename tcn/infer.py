"""Offline Joint4 inference on a single continuous 30 fps shot."""

import argparse
import json
from pathlib import Path

import numpy as np
from base import session
from models import joint_tcn, p3b
from paths import CURRENT, FEATURES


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


def read(path):
    if path is None:
        with np.load(FEATURES / "clip.npz") as clip:
            return clip["x"], clip["tracks"][0, 0, 4:12]
    obj = json.loads(path.read_bytes())
    if obj.get("fps") != 30:
        raise ValueError("Resample input to 30 fps first")
    size = np.array(obj["size"], dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or size.min() <= 0:
        raise ValueError("Invalid image size")
    x = p3b.trajectories(obj["points"], size)
    c = obj.get("corners")
    if c is None:
        return x, None
    corners = np.asarray(c, dtype=float)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Expected four calibrated pixel pairs")
    corners = corners / size
    if (
        abs(
            np.sum(
                corners[:, 0] * np.roll(corners[:, 1], -1)
                - corners[:, 1] * np.roll(corners[:, 0], -1)
            )
        )
        < 1e-6
    ):
        raise ValueError("Degenerate court")
    return x, corners.ravel()


def decode(scores, xyz, x, trees, calibrated):
    _, events = p3b.decode(scores, x, trees, joint=True)
    bounds = sorted({(e["p3_start"], e["p3_end"]) for e in events})
    for e in events:
        e["is_serve"] = e["event"] == "hit" and e["frame_index"] == e["p3_start"]
    result = dict(fps=30, frames=len(x), rallies=bounds, events=events)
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
        help="JSON containing fps, size, points and optional corners",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, default=CURRENT)
    p.add_argument("--cuda", action="store_true")
    a = p.parse_args()
    net, trees = load_model(a.model, a.cuda)
    x, corners = read(a.input)
    if len(x) < 1:
        raise ValueError("Empty track")
    scores, xyz = joint_tcn.predict(net, x, corners)
    result = decode(scores, xyz, x, trees, corners is not None)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False)
    print(
        len(x),
        "frames",
        len(result["events"]),
        "events",
        len(result["rallies"]),
        "rallies",
        a.out,
    )


if __name__ == "__main__":
    main()
