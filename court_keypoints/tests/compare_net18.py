"""Replay deployed ONNX separately and compare every original point + TCN encoding."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os, sys, json
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
TB = Path(os.environ.get("COURT_V2_ROOT", "/mnt/data_7t/xiaoshu/code/Tennis-Ball"))
sys.path[:0] = [str(TB), str(ROOT.parent)]
from models.court_pose_768x448_infer import predict, DEFAULT_MODEL
from tcn.models.net_geometry import encode


def init():
    global s
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    cv2.setNumThreads(1)
    s = ort.InferenceSession(
        str(DEFAULT_MODEL), opts, providers=["CPUExecutionProvider"]
    )


def compare(item):
    gt, pred, draft = item
    assert gt["name"] == pred["name"] == draft["name"]
    assert (
        gt["points"] == draft["points"]
        and pred["net"]["extra"] == draft["suggested_points"]
    )
    frame = cv2.imread(gt["file"])
    old = predict(s, frame)
    before = old[0]["keypoints"] if old else []
    after = [p for p in pred["keypoints"] if p["id"] <= 16]
    assert json.loads(json.dumps(before)) == after, (gt["name"], before, after)
    extra = {str(p["id"]): [p["x"], p["y"]] for p in pred["keypoints"] if p["id"] > 16}
    assert extra == draft["suggested_points"]
    assert set(extra) in (set(), {"17", "18"})
    v = encode(pred["net"]["net_points"], gt["wh"])
    np.testing.assert_array_equal(v, np.asarray(pred["net"]["tcn_input"], np.float32))
    return gt["split"], len(before), bool(extra), len(pred["keypoints"]) == 18


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    original = json.loads((ROOT / "data/current_snapshot.json").read_bytes())
    predictions = [
        json.loads(line)
        for line in (args.folder / "inference.jsonl").read_text().splitlines()
    ]
    drafts = json.loads((args.folder / "draft.json").read_bytes())
    assert len(original) == len(predictions) == len(drafts) == 772
    with ProcessPoolExecutor(max_workers=8, initializer=init) as pool:
        checked = list(pool.map(compare, zip(original, predictions, drafts)))
    out = dict(
        deployed=str(DEFAULT_MODEL),
        images=len(checked),
        original_points=sum(x[1] for x in checked),
        changed=0,
        by_split={
            s: dict(
                images=sum(a == s for a, b, c, d in checked),
                net_pair=sum(c for a, b, c, d in checked if a == s),
                full18=sum(d for a, b, c, d in checked if a == s),
            )
            for s in ("train", "val", "monitor")
        },
    )
    print(json.dumps(out, indent=2))
    with (args.folder / "comparison.json").open("x") as f:
        json.dump(out, f, indent=2)
