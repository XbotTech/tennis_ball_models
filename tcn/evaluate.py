"""Score all fixed validation windows with one-to-one event matching."""

import argparse
import json
from pathlib import Path

import numpy as np
from infer import decode, load_model
from models import joint_tcn, net_geometry, p3b
from paths import CURRENT, REFIT, REVIEW, F, J, S
from scipy.optimize import linear_sum_assignment


def pairs(truth, pred, tolerance):
    """One-to-one matching using the maximum allowed error per endpoint."""
    if not len(truth) or not len(pred):
        return []
    a = np.asarray(truth).reshape(len(truth), -1)
    b = np.asarray(pred).reshape(len(pred), -1)
    distance = np.abs(a[:, None] - b[None, :])
    valid = distance.max(axis=2) <= tolerance
    rows, cols = linear_sum_assignment(np.where(valid, distance.sum(axis=2), 1e8))
    return [(truth[i], pred[j]) for i, j in zip(rows, cols) if valid[i, j]]


def counts(n, truth, pred):
    return np.array([n, len(pred) - n, len(truth) - n])


def geometry(net):
    synthetic, observed, near = [], [], []
    for tag in ("val_clean", "val_stress", "observed"):
        x = np.load(S / (tag + ".npy"), mmap_mode="r")
        y = np.concatenate(
            [
                net.run(
                    ["xyz"],
                    net_geometry.inputs(
                        np.ascontiguousarray(x[j : j + 96, :, :13]), net
                    ),
                )[0]
                for j in range(0, len(x), 96)
            ]
        )
        d = np.linalg.norm(y - x[:, :, 13:16], axis=2)
        full = np.load(J / (tag + ".npz"))["full"].astype(bool)
        measured = tag == "observed"
        mask = x[:, :, 24 if measured else 23].astype(bool)
        for group in (~full, full):
            (observed if measured else synthetic).append(
                d[mask & group[:, None]].mean()
            )
        if not measured:
            recent = (
                np.lib.stride_tricks.sliding_window_view(
                    np.pad(x[:, :, 16], ((0, 0), (12, 0))), 13, axis=1
                ).max(2)
                > 0.5
            )
            near.append(d[mask & recent].mean())
    print(
        "Mean 3D distance (m)",
        dict(
            zip(
                ["synthetic", "observed_short", "observed_full", "synthetic_post_hit"],
                map(float, [np.mean(synthetic), *observed, np.mean(near)]),
            )
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=CURRENT)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--tolerance", type=int, default=5)
    p.add_argument(
        "--geometry", action="store_true", help="Also score three sets of 3D windows"
    )
    a = p.parse_args()
    if a.tolerance < 0:
        p.error("Negative tolerance")
    net, trees = load_model(a.model, a.cuda)
    is_test = a.split == "test"
    index = json.loads(
        ((REVIEW / "test_index.json") if is_test else J / "val_index.json").read_bytes()
    )
    targets = json.loads(
        ((REFIT / "corrected30.json") if is_test else F / "target.json").read_bytes()
    )
    split = json.loads((F / "split.json").read_bytes())
    assert len(index) == (12 if is_test else 54)
    assert set(index) == (set(targets) if is_test else set(split["val"]))
    assert set(index).isdisjoint(split["train"])
    windows = np.load(
        REVIEW / "test_input.npy" if is_test else F / "val_input.npy", mmap_mode="r"
    )
    offset = 0
    total = {
        key: np.zeros(3, dtype=int) for key in ("hit", "bounce", "volley", "rallies")
    }
    for key, (n, starts) in index.items():
        batch = windows[offset : offset + len(starts)]
        offset += len(starts)
        merged = np.zeros((n, 10), np.float32)
        den = np.zeros((n, 1), np.float32)
        xyv = np.zeros((n, 3), np.float32)
        for i in range(0, len(batch), 64):
            tracks = batch[i : i + 64]
            # Existing event/geometry metrics intentionally ignore the optional fault channel.
            scores, xyz, motion = net.run(
                ["scores", "xyz", "motion_hit"], net_geometry.inputs(tracks, net)
            )
            outputs = np.concatenate([scores[:, :, :6], xyz, motion], axis=2)
            for start, track, out in zip(
                starts[i : i + 64], tracks, outputs, strict=True
            ):
                size = min(n - start, 256)
                sl = slice(start, start + size)
                xyv[sl] = track[:size][:, [0, 1, 12]]
                merged[sl] += out[:size] * p3b.WEIGHT[:size]
                den[sl] += p3b.WEIGHT[:size]
        assert den.min() > 0
        merged /= den
        xyv[xyv[:, 2] == 0, :2] = 0
        valid = bool(batch[0, 0, 4:12].any())
        scores = joint_tcn.motion_scores(merged, valid)
        pred = decode(scores, merged[:, 6:9], xyv, trees, False)
        truth = targets[key]
        for kind in ("hit", "bounce"):
            gt = [e[0] for e in truth["events"] if e[1] == kind]
            frames = [e["frame_index"] for e in pred["events"] if e["event"] == kind]
            match = pairs(gt, frames, a.tolerance)
            total[kind] += counts(len(match), gt, frames)
            if kind == "hit":
                g = {e[0] for e in truth["events"] if "Volley" in str(e[2])}
                v = {e["frame_index"] for e in pred["events"] if e.get("is_volley")}
                total["volley"] += counts(
                    sum(i in g and j in v for i, j in match), g, v
                )
        g, v = truth["rallies"], pred["rallies"]
        total["rallies"] += counts(len(pairs(g, v, 30)), g, v)
    total["events"] = total["hit"] + total["bounce"]
    assert offset == len(windows)
    print(len(index), "videos", offset, "windows")
    for name, (tp, fp, fn) in total.items():
        print(
            name,
            "TP",
            tp,
            "FP",
            fp,
            "FN",
            fn,
            "F1",
            round(2 * tp / max(1, 2 * tp + fp + fn), 5),
        )

    if a.geometry:
        geometry(net)


if __name__ == "__main__":
    main()
