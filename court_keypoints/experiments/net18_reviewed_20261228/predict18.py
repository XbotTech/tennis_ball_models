"""Inference entry for the reviewed-post model. No change to the released predictor."""

import argparse, json, sys
from pathlib import Path
import cv2, onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "inference"))
import court_pose_768x448_infer as original


def session(path=HERE / "court18.onnx", gpu=False):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if gpu:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                dict(
                    device_id=0,
                    gpu_mem_limit=2147483648,
                    arena_extend_strategy="kSameAsRequested",
                    cudnn_conv_algo_search="HEURISTIC",
                ),
            ),
        )
    s = ort.InferenceSession(str(path), opts, providers=providers)
    if gpu:
        assert s.get_providers()[0] == "CUDAExecutionProvider"
    return s


def decode_base(raw, shape, scale, pad):
    pts = original.decode_points(raw, shape, scale, pad, 0)
    obj = original.assemble_court(pts, 0.5, 0.25, shape)
    return obj[0]["keypoints"] if obj else []


def decode_posts(raw, shape, scale, pad, conf=0.25):
    h, w = shape[:2]
    out = []
    for q in raw:
        i = int(q[5]) + 1
        assert i in (17, 18)
        x, y = (q[6:8].astype(float) - pad) / scale
        if not (0 <= x < w and 0 <= y < h and q[4] > conf):
            continue
        out.append(
            dict(
                id=i,
                x=float(x),
                y=float(y),
                valid=True,
                detection_confidence=float(q[4]),
                source="net_post_head",
            )
        )
    return out


def infer(s, im):
    x, scale, pad = original.preprocess(im)
    raw, posts = s.run(None, {"images": x})
    assert raw.shape == (1, 300, 9) and posts.shape == (1, 2, 9)
    pts = decode_base(raw[0], im.shape, scale, pad) + decode_posts(
        posts[0], im.shape, scale, pad
    )
    return dict(
        keypoints=pts,
        missing_keypoint_ids=sorted(set(range(1, 19)) - {p["id"] for p in pts}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    im = cv2.imread(args.image)
    if im is None:
        raise FileNotFoundError(args.image)
    print(json.dumps(infer(session(gpu=args.gpu), im), indent=2, allow_nan=False))
