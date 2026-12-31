"""Append a one-way net-fault output to a frozen Joint4 graph."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper
from torch import nn

from base import session, sha
from models.joint_tcn import NET_FAULT_THRESHOLD
from models.net_geometry import for_samples, uses_net
from models.net_geometry import inputs as feed
from netfault_features import BASE_SHA, ROOT, base_path, selected, taps
from train_netfault import NetFaultHead


class Branch(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, tracks, xyz, *hidden):
        points = hidden[-1] if self.head.with_net else None
        averaged = []
        for t in hidden[:4]:
            original, mirror = t.chunk(2, dim=0)
            averaged.append((original + mirror) * 0.5)
        logits = self.head(torch.cat(averaged, 1), tracks, xyz, points)
        return logits.sigmoid().unsqueeze(-1)


def merge(data, run, *, head=None, point_order="17x,17y,18x,18y,valid"):
    width = len(point_order.split(","))
    checkpoint = torch.load(run / "net_fault.pt", map_location="cpu", weights_only=True)
    if checkpoint["base"] != BASE_SHA:
        raise ValueError("Frozen model mismatch")
    if head is None:
        head = NetFaultHead(with_net=checkpoint.get("with_net", False))
    head.load_state_dict(checkpoint["head"])
    graph = onnx.load(str(base_path(data)))
    intermediates = taps(graph.graph)
    inputs = ["tracks", "xyz", *intermediates]
    if head.with_net:
        graph.graph.input.append(
            helper.make_tensor_value_info("net_points", TensorProto.FLOAT, ["batch", width])
        )
        inputs.append("net_points")
    buffer = io.BytesIO()
    torch.onnx.export(
        Branch(head).eval(),
        (
            torch.randn(2, 256, 13),
            torch.randn(2, 256, 3),
            *(torch.randn(4, 128, 256) for _ in intermediates),
            *((torch.randn(2, width),) if head.with_net else ()),
        ),
        buffer,
        opset_version=17,
        input_names=inputs,
        output_names=["fault"],
        dynamo=False,
        dynamic_axes={
            k: {0: "twice_batch" if k in intermediates else "batch"}
            for k in inputs + ["fault"]
        },
    )
    branch = onnx.compose.add_prefix(onnx.load_from_string(buffer.getvalue()), "nf_")
    base = graph.graph
    for node in base.node:
        for wires in (node.input, node.output):
            for i, name in enumerate(wires):
                if name == "scores":
                    wires[i] = "scores_joint4"
    for tensor in base.value_info:
        if tensor.name == "scores":
            tensor.name = "scores_joint4"
    for node in branch.graph.node:
        for i, name in enumerate(node.input):
            if name.startswith("nf_") and name[3:] in inputs:
                node.input[i] = name[3:]
    base.node.extend(branch.graph.node)
    base.initializer.extend(branch.graph.initializer)
    base.node.append(
        helper.make_node(
            "Concat",
            ["scores_joint4", "nf_fault"],
            ["scores"],
            axis=2,
            name="append_net_fault",
        )
    )
    assert base.output[0].name == "scores"
    base.output[0].CopyFrom(
        helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", 256, 7])
    )
    meta = {e.key: e.value for e in graph.metadata_props}
    meta.update(
        channels=meta["channels"] + ",net_fault",
        net_fault_threshold=str(NET_FAULT_THRESHOLD),
        net_fault_decode="independent_peaks",
        net_fault_base=BASE_SHA,
        net_fault_sha=sha(run / "net_fault.pt"),
    )
    if head.with_net:
        meta["net_points_order"] = point_order
    helper.set_model_props(graph, meta)
    onnx.checker.check_model(graph)
    return graph


@torch.inference_mode()
def verify(data, run, path, cuda):
    a = selected(data, "val")
    with np.load(run / "val_predictions.npz") as pred:
        np.testing.assert_array_equal(pred["id"], a["id"])
        expected = pred["prob"]
    augmented = session(path, cuda)
    original = session(base_path(data), cuda)
    points = for_samples(data, "val", a) if uses_net(augmented) else None
    # The complete validation subset is compared against cached CPU results.
    # Also run both graphs on identical live batches on each provider.
    report = {}
    for count in (1, 3, 16):
        x = a["tracks"][:count]
        old = original.run(None, {"tracks": x})
        s, y, m = augmented.run(
            None, feed(x, augmented, None if points is None else points[:count])
        )
        errors = []
        for v, w in zip((s[:, :, :6], y, m), old, strict=True):
            np.testing.assert_allclose(v, w, rtol=0, atol=1.0e-5)
            errors.append(float(np.max(np.abs(v - w))))
        np.testing.assert_allclose(s[:, :, 6], expected[:count], rtol=0, atol=1.0e-3)
        report[str(count)] = errors
    if not cuda:
        from models.joint_tcn import net_fault_peaks

        checkpoint = torch.load(
            run / "net_fault.pt", map_location="cpu", weights_only=True
        )
        head = NetFaultHead(with_net=checkpoint.get("with_net", False)).eval()
        head.load_state_dict(checkpoint["head"])
        t = NET_FAULT_THRESHOLD
        ref = onnx.load(str(base_path(data)))
        names = taps(ref.graph)
        for name in names:
            ref.graph.output.append(
                helper.make_tensor_value_info(name, TensorProto.FLOAT, [None, 128, 256])
            )
        # Compare both CPU graphs with identical batches. Cached training predictions
        # came from PyTorch CUDA and can differ due to convolution precision.
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        frozen = ort.InferenceSession(
            ref.SerializeToString(), opts, providers=["CPUExecutionProvider"]
        )
        maxerr = np.zeros(4)
        trainerr = 0.0
        diffs = 0
        probs = []
        for i in range(0, len(expected), 24):
            sl = slice(i, i + 24)
            x = a["tracks"][sl]
            s, y, m = augmented.run(
                None, feed(x, augmented, None if points is None else points[sl])
            )
            old = original.run(None, {"tracks": x})
            taps_out = frozen.run(names, {"tracks": x})
            hidden = np.concatenate(
                [(h[: len(x)] + h[len(x) :]) * 0.5 for h in taps_out], 1
            )
            prob = (
                head(
                    torch.from_numpy(hidden),
                    torch.from_numpy(x),
                    torch.from_numpy(old[1]),
                    None if points is None else torch.from_numpy(points[sl]),
                )
                .sigmoid()
                .numpy()
            )
            delta = [
                abs(v - w).max() for v, w in zip((s[:, :, :6], y, m), old, strict=True)
            ]
            maxerr = np.maximum(maxerr, delta + [abs(s[:, :, 6] - prob).max()])
            trainerr = max(trainerr, float(abs(s[:, :, 6] - expected[sl]).max()))
            for a1, b1 in zip(s[:, :, 6], expected[sl], strict=True):
                diffs += int(
                    not np.array_equal(net_fault_peaks(a1, t), net_fault_peaks(b1, t))
                )
            probs.append(s[:, :, 6])
        if not (maxerr[:3].max() < 1.0e-5 and maxerr[3] < 1.0e-4):
            raise ValueError(f"CPU parity error {maxerr}")
        from train_netfault import measure

        report.update(
            all_val_windows=len(expected),
            max_error=maxerr.tolist(),
            cuda_training_score_delta=trainerr,
            cuda_training_peak_differences=diffs,
            onnx_val_5frames=measure(
                np.concatenate(probs), a, np.arange(len(expected)), t
            ),
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    dest = args.run / "joint4_net_fault.onnx"
    if dest.exists():
        raise FileExistsError(dest)
    pending = dest.with_suffix(".pending.onnx")
    onnx.save(merge(args.data, args.run), str(pending))
    reports = {}
    for gpu in [True, False] if args.cuda else [False]:
        report = verify(args.data, args.run, pending, gpu)
        print("GPU" if gpu else "CPU", report, flush=True)
        reports["cuda" if gpu else "cpu"] = report
    reports["model_sha"] = sha(pending)
    pending.rename(dest)
    (args.run / "parity.json").write_text(json.dumps(reports, indent=2))
    print("saved", dest)
