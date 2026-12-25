from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from base import session, sha
from netfinish import NetFinish
from paths import C3, FEATURES
from refiner_depth import DepthRefiner
from torch import nn


def rename(m, sub):
    for node in m.graph.node:
        for wire in [node.input, node.output]:
            for i, v in enumerate(wire):
                wire[i] = sub.get(v, v)
    for v in m.graph.value_info:
        v.name = sub.get(v.name, v.name)


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.tail = NetFinish()
        self.depth = DepthRefiner()

    def forward(self, x, s, a, m, k):
        return self.tail(x, s, a, m), self.depth(x, s, a, m, k)


def build(tag):
    dest = Path(tag)
    dest.mkdir(exist_ok=False)
    m = Correction().eval()
    n = ["tracks", "old_s46", "old_xyz46", "motion_hit", "base_xyz", "scores", "xyz"]
    torch.onnx.export(
        m,
        tuple(torch.rand(2, 256, d) for d in (13, 6, 3, 1, 3)),
        str(dest / "delta.onnx"),
        input_names=n[:5],
        output_names=n[5:],
        opset_version=17,
        dynamo=False,
        dynamic_axes={k: {0: "batch"} for k in n},
    )
    a = onnx.load(C3)
    assert sha(C3) == "9ac08abe9f4541bbefb6eb75876a78c3ed9102ee4f6d341e5348e0b509c66efb"
    assert any("base_xyz" in z.output for z in a.graph.node)
    a.graph.output.extend(
        [
            onnx.helper.make_tensor_value_info(
                "base_xyz", onnx.TensorProto.FLOAT, ["batch", 256, 3]
            )
        ]
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    base = ort.InferenceSession(
        a.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )
    del a.graph.output[-1]
    rename(a, {"scores": "old_s46", "xyz": "old_xyz46"})
    out = onnx.compose.add_prefix(onnx.load(dest / "delta.onnx"), "r46_")
    rename(out, {"r46_" + k: k for k in n})
    a.graph.node.extend(out.graph.node)
    a.graph.initializer.extend(out.graph.initializer)
    for k, v in dict(
        revision46=tag,
        depth_reset=sha("depth.pt"),
        net_finish=sha("net.pt"),
        base46=sha(C3),
    ).items():
        a.metadata_props.add(key=k, value=v)
    onnx.checker.check_model(a)
    filename = dest / "A_G.onnx"
    onnx.save(a, filename)
    print("export", filename, sha(filename), flush=True)
    w = np.load(FEATURES / "clip.npz")["tracks"]
    for gpu in [False, True] if torch.cuda.is_available() else [False]:
        obj = session(filename, gpu)
        maxerr = 0.0
        for count, start in [(1, 140), (5, 223), (12, 450), (17, 134), (32, 208)]:
            u = w[start : start + count]
            raw = base.run(None, {"tracks": u})
            with torch.no_grad():
                s, a = m(*[torch.tensor(t) for t in [u, *raw]])
            p, z, h = obj.run(None, {"tracks": u})
            maxerr = max(
                maxerr,
                float(abs(p - s.numpy()).max()),
                float(abs(z - a.numpy()).max()),
                float(abs(h - raw[2]).max()),
            )
            assert all(np.isfinite(arr).all() for arr in [p, z, h])
        print("GPU", gpu, "max errors", maxerr, flush=True)
        assert maxerr < 0.001
    print("ready", tag)


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="Export an existing Joint4 run to a new subdirectory"
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--name", default="reexport")
    args = parser.parse_args()
    if not args.name or args.name in {".", ".."} or Path(args.name).name != args.name:
        parser.error("Expected a single new subdirectory name")
    os.chdir(args.run)
    build(args.name)
