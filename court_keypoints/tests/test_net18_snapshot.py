"""Offline regression and draft net points. All outputs go to a fresh directory."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import os
import copy
import time
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
from court_net18 import session, estimate, TB
from court_pose_768x448_infer import predict


def init():
    global detector
    cv2.setNumThreads(1)
    detector = session(ROOT / "models/court_best.onnx")


def run(r):
    image = cv2.imread(r["file"])
    assert list(image.shape[1::-1]) == r["wh"]
    raw = predict(detector, image)
    base = raw[0]["keypoints"] if raw else []
    original = copy.deepcopy(base)
    out = estimate(image, base)
    assert original == base == [p for p in out["keypoints"] if p["id"] <= 16]
    assert len(out["keypoints"]) == len(base) + 2 * int(out["net"]["available"])
    return dict(
        n=r["n"], name=r["name"], wh=r["wh"], sha=r["sha"], split=r["split"], **out
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.umask(0o077)
    dest = args.output
    dest.mkdir()
    rows = json.loads((ROOT / "data/current_snapshot.json").read_bytes())
    assert len(rows) == 772

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    weight = sha(ROOT / "models/court_best.onnx")
    assert weight == sha(TB / "models/court_pose_768x448.onnx")
    start = time.monotonic()
    preds = []
    with (
        ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool,
        (dest / "inference.jsonl").open("x") as f,
    ):
        for result in pool.map(run, rows):
            preds.append(result)
            print(
                json.dumps(result, ensure_ascii=False, allow_nan=False),
                file=f,
                flush=True,
            )
            if len(preds) % 100 == 0:
                print(len(preds), round(time.monotonic() - start, 2), flush=True)
    assert weight == sha(ROOT / "models/court_best.onnx")
    draft = []
    for r, res in zip(rows, preds):
        assert res["sha"] == r["sha"]
        extra = res["net"]["extra"]
        assert not set(extra).intersection(r["points"])
        draft.append(
            dict(
                n=r["n"],
                name=r["name"],
                file=r["file"],
                wh=r["wh"],
                sha=r["sha"],
                split=r["split"],
                points=r["points"],
                suggested_points=extra,
                review="pending" if extra else "missing",
                reason=res["net"]["reason"],
            )
        )
    stats = dict(
        images=len(preds),
        preserved=len(preds),
        weights_sha256=weight,
        status=Counter(a["status"] for a in preds),
        pair_by_split={
            s: sum(a["net"]["available"] for a in preds if a["split"] == s)
            for s in ("train", "val", "monitor")
        },
        missing=Counter(a["net"]["reason"] for a in preds if not a["net"]["available"]),
        raw16_full=sum(
            len([k for k in a["keypoints"] if k["id"] <= 16]) == 16 for a in preds
        ),
        all18=sum(len(a["keypoints"]) == 18 for a in preds),
        seconds=time.monotonic() - start,
    )
    (dest / "draft.json").write_text(
        json.dumps(draft, ensure_ascii=False, allow_nan=False, indent=1)
    )
    (dest / "summary.json").write_text(json.dumps(stats, indent=2))
    print(stats)
