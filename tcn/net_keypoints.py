"""Export two upper-edge anchors above the corrected doubles sideline points 15/16."""

import argparse
import json
from pathlib import Path

import numpy as np


def pair(record):
    if record.get("source") != "camera_v2":
        return {"source": "missing"}
    foot = np.asarray(record["net_foot"])
    top = np.asarray(record["net_top"])
    if foot.shape != top.shape or len(top) != 129:
        raise ValueError("Expected paired V2 camera samples")
    # Existing V2 samples are uniformly spaced laterally from post to post.
    # Use identical world coordinates at the foot and top of each sideline.
    u = np.linspace(-0.914, 10.97 + 0.914, len(foot))

    def at(xyz):
        return np.column_stack([np.interp([0, 10.97], u, xy) for xy in xyz.T])

    low, high = at(foot), at(top)
    if high[1, 0] <= high[0, 0] or (low[:, 1] <= high[:, 1]).any():
        return {"source": "missing"}
    return {
        "source": "v2_projection",
        "size": record["size"],
        "sha256": record["sha256"],
        "points": dict(
            zip(("15", "16", "17", "18"), np.vstack((low, high)).tolist(), strict=True)
        ),
        "net_points": high.tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profiles", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    out = {v: pair(d) for v, d in json.loads(args.profiles.read_text()).items()}
    with args.output.open("x") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
    print(
        "Paired upper points", sum("points" in d for d in out.values()), "of", len(out)
    )
