"""Export a shared-trunk model. Original candidates stay separate from post tops."""

import os, sys, torch, onnx, hashlib, json
from pathlib import Path
from net18_model import Posts
from ultralytics import YOLO

M = Path(os.environ["M"])
Y = Path(os.environ["Y"])
torch.set_num_threads(3)


class Aux(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, a, b, c, d):
        return self.head.decode(self.head(a, b, c, d))


class Full(torch.nn.Module):
    def __init__(self, backbone, aux):
        super().__init__()
        self.layers = backbone.model
        self.extra = aux

    def forward(self, x):
        keep = {}
        for i, m in enumerate(self.layers):
            if m.f != -1:
                x = (
                    [x if j == -1 else keep[j] for j in m.f]
                    if isinstance(m.f, list)
                    else keep[m.f]
                )
            x = m(x)
            if i in (2, 4, 6, 10, 13, 16, 19, 22):
                keep[i] = x
        return x[0], self.extra(keep[2], keep[4], keep[16], keep[19])


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    print("selected", state["metrics"])
    head = Posts()
    head.load_state_dict(state["model"])
    aux = Aux(head).eval()
    args = tuple(
        torch.zeros(1, c, 448 // s, 768 // s)
        for c, s in [(256, 4), (512, 8), (256, 8), (512, 16)]
    )
    torch.onnx.export(
        aux,
        args,
        "post_branch.onnx",
        opset_version=17,
        dynamo=False,
        input_names=["f2", "f4", "f16", "f19"],
        output_names=["posts"],
    )
    base = M / "models/court_best.onnx"
    net = onnx.load(base)
    a = onnx.compose.add_prefix(onnx.load("post_branch.onnx"), "net18_")
    link = {
        "net18_f" + str(i): f"/model.{i}/cv2/act/Mul_output_0" for i in (2, 4, 16, 19)
    }
    assert set(link.values()) <= {o for n in net.graph.node for o in n.output}
    assert set(link) == {v.name for v in a.graph.input}
    for n in a.graph.node:
        for j, s in enumerate(n.input):
            if s in link:
                n.input[j] = link[s]
    net.graph.node.extend(a.graph.node)
    net.graph.initializer.extend(a.graph.initializer)
    net.graph.output.extend(a.graph.output)
    meta = {m.key: m.value for m in net.metadata_props}
    meta.update(
        description="Court18 shared YOLO26m Pose26 with frozen points 1-16 and two learned post tops",
        head="Pose26+Posts",
        names=str({k: f"point_{k + 1}" for k in range(18)}),
        kpt_names=str({k: [f"point_{k + 1}"] for k in range(18)}),
        base_sha256=digest(base),
        training_sha256=digest(Y / "snapshot.json"),
        date="2026-12-28",
        net18_epoch=str(state["metrics"]["epoch"]),
    )
    onnx.helper.set_model_props(net, meta)
    onnx.checker.check_model(net)
    onnx.save(net, "court18.onnx")
    model = YOLO(str(M / "models/court_best.pt")).model.float().eval()
    model.fuse(verbose=False)
    full = Full(model, aux).eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, 448, 768)
        full(x)
        jit = torch.jit.trace(full, x, check_trace=False, strict=False)
        torch.jit.save(jit, "court18.torchscript.pt")
    Path("selection.json").write_text(
        json.dumps(
            dict(
                metrics=state["metrics"],
                seed=state["seed"],
                epochs=state["epochs"],
                base=digest(base),
                data=digest(Y / "snapshot.json"),
                onnx=digest(Path("court18.onnx")),
            ),
            indent=2,
        )
    )
    print("exported")


if __name__ == "__main__":
    main()
