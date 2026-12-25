"""Validate manifest paths and verify both model formats on the same window."""

import numpy as np
import torch
from common import CURRENT, DATA, INIT, ROOT, Clips, cfg, get, image, make_aux, sha
from infer import predict


def main():
    print("Using", ROOT)
    split = get(DATA / "split.json")
    assert (
        len(split["train"]) == 273
        and len(split["val"]) == 54
        and not set(split["train"]) & set(split["val"])
    )
    for key, count in [("train", 6467), ("val", 1983), ("joint_camera", 925)]:
        rows = get(DATA / (key + ".json"))
        assert len(rows) == count
        dataset = Clips(rows)
        for r in rows:
            x = dataset.files[r["file"]]
            assert (
                x.shape[1:] == (8, 224, 224, 3)
                and x.dtype == np.uint8
                and 0 <= r["index"] < len(x)
            )
            if key != "joint_camera":
                assert r["video"] in split[key] and 0 <= r["y"] < 6
        if key == "val":
            clip = dataset[0][0]
        print(key, count, "clips in", len(dataset.files), "caches")
    assert sha(INIT) == cfg["init_sha256"]
    torch.set_num_threads(2)
    with torch.no_grad():
        model = make_aux(CURRENT / "side2_tsm4.pt").eval()
        native = model(image(torch.from_numpy(clip[None]))).numpy()[0]
    onnx = predict(clip, CURRENT / "slowfast_action6_side.onnx")
    np.testing.assert_allclose(native, onnx, atol=1e-4, rtol=1e-4)
    print("SlowFast OK; PyTorch and ONNX agree")


if __name__ == "__main__":
    main()
