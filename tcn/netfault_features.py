"""Read the four frozen Joint4 temporal features before their event convolutions."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from base import sha

BASE_SHA = "0a74bc33d036e26eab370d12861cb9e364e8950d7b023029ffd0a97576e66c96"
ROOT = Path(__file__).resolve().parent / "data/net_1229"
POST_CACHE = ROOT.parents[1] / "runs/netpost_1229"
FROZEN = POST_CACHE / "frozen"


def base_path(data):
    path = (
        data / "cache/experiments/20261223_luna_joint_review/review046/joint4/A_G.onnx"
    )
    if sha(path) != BASE_SHA:
        raise ValueError("Expected frozen review046 Joint4")
    return path


def taps(graph):
    nodes = {n.name: n for n in graph.node}
    return [nodes[f"/layers.{i}/event/Conv"].input[0] for i in (1, 3, 4, 5)]


def selected(data, split):
    with np.load(data / f"{split}_windows.npz", allow_pickle=False) as a:
        # Windows already exclude unknown shots. Event order is metadata only.
        return {k: a[k] for k in a.files}


def extract(data, out):
    out.mkdir(parents=True, exist_ok=False)
    model = onnx.load(str(base_path(data)))
    names = taps(model.graph)
    for k in names:
        model.graph.output.append(
            onnx.helper.make_tensor_value_info(
                k, onnx.TensorProto.FLOAT, [None, 128, 256]
            )
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    session = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    hashes = {}
    for tag in ("train", "val"):
        a = selected(data, tag)
        hashes[tag] = sha(data / f"{tag}_windows.npz")
        tracks = a["tracks"]
        z = np.lib.format.open_memmap(
            out / f"{tag}.npy", "w+", dtype=np.float32, shape=(len(tracks), 512, 256)
        )
        for i in range(0, len(tracks), 24):
            x = tracks[i : i + 24]
            h = session.run(names, {"tracks": x})
            if any(t.shape != (2 * len(x), 128, 256) for t in h):
                raise ValueError("Unexpected mirror batch")
            # Joint4 concatenates the original batch and its horizontal mirror.
            z[i : i + len(x)] = np.concatenate(
                [(t[: len(x)] + t[len(x) :]) * 0.5 for t in h], axis=1
            )
        if not np.isfinite(z).all():
            raise ValueError("Invalid features")
        z.flush()
        print(tag, z.shape, "positive", a["contact"].sum(), flush=True)
    (out / "hashes.json").write_text(
        json.dumps(dict(base=BASE_SHA, **hashes), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    extract(a.data, a.out)
