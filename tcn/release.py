"""Attach temporal correction, reentry gate and calibrated ranking forests."""

import argparse
import json
from pathlib import Path

import onnx
import torch
from base import sha
from continuity import Adapter
from export import rename
from paths import REFIT, REVIEW
from temporal import TemporalCorrection


def build_temporal(base, checkpoint, out):
    name = "g2400m0"
    net = TemporalCorrection(checkpoint).eval()
    dest = out / "temporal"
    dest.mkdir()
    graph = onnx.load(base)
    assert [q.name for q in graph.graph.output] == ["scores", "xyz", "motion_hit"]
    w = ["tracks", "s76_base", "xyz", "motion_hit", "scores"]
    torch.onnx.export(
        net,
        tuple(torch.rand(2, 256, l) for l in [13, 6, 3, 1]),
        str(dest / "delta.onnx"),
        dynamo=False,
        opset_version=17,
        input_names=w[:4],
        output_names=w[4:],
        dynamic_axes={t: {0: "batch"} for t in w},
    )
    rename(graph, {"scores": "s76_base"})
    delta = onnx.compose.add_prefix(onnx.load(dest / "delta.onnx"), "adj76_")
    rename(delta, {"adj76_" + k: k for k in w})
    graph.graph.node.extend(delta.graph.node)
    graph.graph.initializer.extend(delta.graph.initializer)
    for k, v in {
        "review76": name,
        "review76_labels": sha(REVIEW / "target.json"),
        "review76_net": sha(REVIEW / "net_events.json"),
        "review76_base": sha(base),
    }.items():
        graph.metadata_props.add(key=k, value=v)
    onnx.checker.check_model(graph)
    p = dest / "A_G.onnx"
    onnx.save(graph, p)
    return p


def forest(path):
    meta = {r.key: r.value for r in onnx.load(path).metadata_props}
    data = json.loads(meta["rankers"])
    if len(data) != 4:
        raise ValueError("Expected four scoring forests")
    return data


def blend(config, oldr, newr):
    n, p, offset, frac = config
    output = []
    for k, (o, t) in enumerate(zip(oldr, newr)):
        if k == 3:
            output.append(o)
            continue
        gain = n if k < 2 else p
        base = offset if k == 0 else 0
        f = []
        for (a, trees), weight in [(o, 1 - frac), (t, frac)]:
            if not weight:
                continue
            base += gain * weight * a
            for tree in trees:
                f.append([row[:4] + [row[4] * weight * gain] for row in tree])
        output.append([base, f])
    return output


def build_release(prior, out, second=REFIT / "A_G.onnx"):
    params = [1.25, 0.65, 0.5, 0.12]
    out.mkdir(parents=True)
    model = Adapter(0.99, 1.0, 1.0, 1.0).eval()
    f = out / "bridge.onnx"
    keys = ["tracks", "before_gate", "scores"]
    torch.onnx.export(
        model,
        (torch.rand(2, 256, 13), torch.rand(2, 256, 6)),
        str(f),
        input_names=keys[:2],
        output_names=keys[2:],
        opset_version=17,
        dynamo=False,
        dynamic_axes={k: {0: "batch"} for k in keys},
    )
    g = onnx.load(prior)
    rename(g, {"scores": "before_gate"})
    delta = onnx.compose.add_prefix(onnx.load(f), "cont_")
    rename(delta, {"cont_" + k: k for k in keys})
    g.graph.node.extend(delta.graph.node)
    g.graph.initializer.extend(delta.graph.initializer)
    meta = {r.key: r.value for r in g.metadata_props}
    meta.update(
        rankers=json.dumps(
            blend(params, forest(prior), forest(second)),
            separators=(",", ":"),
            allow_nan=False,
        ),
        continuity="same_edge_v2",
        rank_mix=json.dumps(params),
        base_sha=sha(prior),
        second_sha=sha(second),
    )
    onnx.helper.set_model_props(g, meta)
    onnx.checker.check_model(g)
    onnx.save(g, out / "A_G.onnx")

    print("Release SHA256", sha(out / "A_G.onnx"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=REVIEW / "tcn76/A_G.onnx")
    parser.add_argument("--second", type=Path, default=REFIT / "A_G.onnx")
    args = parser.parse_args()
    build_release(args.prior, args.out, args.second)
