import torch, cv2, json, numpy as np, os, onnx
from predict18 import session, infer, original

torch.set_num_threads(2)
cv2.setNumThreads(1)
o = onnx.load("court18.onnx")
b = onnx.load(os.environ["M"] + "/models/court_best.onnx")
assert all(a == z for a, z in zip(o.graph.node, b.graph.node))
assert all(a == z for a, z in zip(o.graph.initializer, b.graph.initializer))
print("verified old ops and weights", len(b.graph.node), len(b.graph.initializer))
new = session("court18.onnx")
old = session(os.environ["M"] + "/models/court_best.onnx")
jit = torch.jit.load("court18.torchscript.pt", map_location="cpu").eval()
for i, r in enumerate(
    r
    for r in json.load(open(os.environ["Y"] + "/snapshot.json"))
    if r["split"] == "val"
):
    im = cv2.imread(r["file"])
    x = original.preprocess(im)[0]
    base, aux = new.run(None, {"images": x})
    assert np.array_equal(old.run(None, {"images": x})[0], base)
    if i in [0, 20, 52]:
        with torch.no_grad():
            y, pt = jit(torch.from_numpy(x))
        expected = infer(new, im)
        actual = original.predict(new, im)[0]
        assert all(actual[k] == expected[k] for k in ("keypoints", "missing_keypoint_ids"))
        print(
            "test cpu",
            r["n"],
            np.max(abs(pt.numpy() - aux)),
            [p["id"] for p in expected["keypoints"]],
        )
        assert np.allclose(pt.numpy(), aux, atol=0.005)
print("CPU parity complete", i + 1)
