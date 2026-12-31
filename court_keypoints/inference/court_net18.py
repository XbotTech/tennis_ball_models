"""Optional 17/18 from the existing V2 camera. No changes to detector outputs or weights."""

import argparse
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TB = Path(os.environ.get("COURT_V2_ROOT", "/mnt/data_7t/xiaoshu/code/Tennis-Ball"))
sys.path[:0] = [str(TB), str(ROOT.parent), str(ROOT / "inference")]
from tcn.net_keypoints import pair
from utils.court_calibration_v2 import Camera, calibrate, ground
from utils.court_lines_v2 import NET, XYZ


def net_pair(record, wh):
    """Keep raw IDs 15/16 intact. TCN's ground references are *not* those raw posts."""

    def missing(reason):
        return dict(
            available=False,
            reason=reason,
            net_points=None,
            extra={},
            tcn_input=[0.0] * 5,
        )

    if record.get("status") != "camera_v2" or not record.get("camera"):
        return missing(record.get("reason") or "unverified_camera")
    w, h = wh
    camera = Camera.from_dict(record["camera"])
    xyz = XYZ[NET]
    if (camera.local(xyz)[:, 2] <= 0).any():
        return missing("net_behind_camera")
    top = camera.project(xyz)
    low = camera.project(ground(xyz[:, :2]))
    if not (np.isfinite(top).all() and np.isfinite(low).all()):
        return missing("invalid_projection")
    result = pair(
        dict(source="camera_v2", net_top=top, net_foot=low, size=wh, sha256=None)
    )
    if result["source"] == "missing":
        return missing("net_geometry")
    xy = np.asarray(result["net_points"])
    if not ((xy >= 0).all() and (xy < [w, h]).all()):
        return missing("net_out_of_frame")
    return dict(
        available=True,
        source="v2_projection",
        reason=None,
        net_points=xy.tolist(),
        extra={"17": xy[0].tolist(), "18": xy[1].tolist()},
        tcn_input=[*(xy / [w, h]).ravel().tolist(), 1.0],
    )


def extend(keypoints, record, wh):
    """Append separate, explicitly projected points only after all original decisions."""
    net = net_pair(record, wh)
    extras = [
        dict(id=int(k), x=x, y=y, source="v2_projection", valid=True)
        for k, (x, y) in net["extra"].items()
    ]
    return dict(keypoints=[*keypoints, *extras], net=net, status=record.get("status"))


def estimate(frame, keypoints):
    try:
        record, _ = calibrate(frame, keypoints)
    except (ValueError, cv2.error, np.linalg.LinAlgError) as err:
        record = dict(status="unavailable", reason=str(err))
    return extend(keypoints, record, frame.shape[1::-1])


def session(weights):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(weights), opts, providers=["CPUExecutionProvider"])


if __name__ == "__main__":
    from court_pose_768x448_infer import predict

    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("image", type=Path)
    arg.add_argument("--weights", type=Path, default=ROOT / "models/court_best.onnx")
    arg.add_argument("--output", type=Path, required=True)
    args = arg.parse_args()
    frame = cv2.imread(str(args.image))
    if frame is None:
        raise ValueError("Cannot read image")
    raw = predict(session(args.weights), frame)
    output = estimate(frame, raw[0]["keypoints"] if raw else [])
    output.update(image=str(args.image), wh=frame.shape[1::-1])
    with args.output.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
