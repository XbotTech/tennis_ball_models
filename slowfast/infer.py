"""Classify a cropped clip, an eight-frame source window or a cached example."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from common import CLASSES, CURRENT, DATA, LABELS, Clips, get, image
from PIL import Image, ImageOps


def crop(frames, points):
    if len(frames) != 8 or len(points) != 8:
        raise ValueError("Expected eight frames and eight points")
    w, h = frames[0].size
    if any(f.size != (w, h) or f.getexif().get(274, 1) != 1 for f in frames):
        raise ValueError("Use unrotated frames of equal size")
    visible = [
        (x, y)
        for point in points
        if point is not None
        for x, y in [point]
        if 0 <= x < w and 0 <= y < h
    ]
    box = (0, 0, w, h)
    if visible:
        xs, ys = zip(*visible)
        box = (
            max(0, math.floor(min(xs) - 64)),
            max(0, math.floor(min(ys) - 64)),
            min(w, math.floor(max(xs) + 64) + 1),
            min(h, math.floor(max(ys) + 64) + 1),
        )
    return np.stack(
        [
            np.asarray(
                ImageOps.pad(
                    f.convert("RGB").crop(box),
                    (224, 224),
                    method=Image.Resampling.BILINEAR,
                    color=(124, 116, 104),
                )
            )
            for f in frames
        ]
    )


def classify(logits, score):
    if score is not None and not 0 <= score <= 1:
        raise ValueError("Invalid volley score")
    y = torch.as_tensor(logits).reshape(8)
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite logits")
    action = y[:6].softmax(0)
    side = y[6:].softmax(0)
    result = dict(
        ground=dict(zip(CLASSES, action.tolist())),
        side=dict(zip(["FH", "BH"], side.tolist())),
    )
    if score is None:
        return dict(
            result, label=CLASSES[int(action.argmax())], confidence=action.max().item()
        )
    volley = score >= 0.84
    i = int(side.argmax()) * 4 if volley else [1, 2, 3, 5, 6, 7][int(action.argmax())]
    return dict(
        result,
        label=LABELS[i],
        class_id=i,
        is_volley=volley,
        confidence=(side if volley else action).max().item(),
    )


def predict(clip, path):
    if clip.shape != (8, 224, 224, 3) or clip.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 [8,224,224,3]")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    x = image(torch.from_numpy(clip[None])).numpy()
    return np.concatenate(
        session.run(["action_logits", "side_logits"], {"clips": x}), 1
    )[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=CURRENT / "slowfast_action6_side.onnx")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sample", type=int, help="Zero-based validation row")
    g.add_argument("--clip", type=Path, help="Cropped RGB uint8 NPY")
    g.add_argument("--frames", type=Path, nargs=8)
    p.add_argument(
        "--points", type=Path, help="JSON array of eight pixel pairs or nulls"
    )
    p.add_argument(
        "--volley-score", type=float, help="Joint4 probability for the center hit"
    )
    a = p.parse_args()
    if bool(a.frames) != bool(a.points):
        p.error("Supply --frames and --points together")
    if a.sample is not None:
        clip = Clips([get(DATA / "val.json")[a.sample]])[0][0]
    elif a.clip:
        clip = np.load(a.clip, allow_pickle=False)
    else:
        clip = crop([Image.open(f) for f in a.frames], get(a.points))
    print(json.dumps(classify(predict(clip, a.model), a.volley_score), indent=2))


if __name__ == "__main__":
    main()
