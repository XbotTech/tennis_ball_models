"""Preflight the server inputs and read a single inference batch."""

import json

import numpy as np
from base import sha
from infer import load_model
from paths import C3, CURRENT, FEATURES, REFIT, REVIEW, ROOT, B, F, J, M, S, Y


def main():
    print("Using", ROOT)
    files = [
        C3,
        CURRENT,
        Y / "train_input.npy",
        Y / "train_aug.npz",
        F / "split.json",
        F / "target.json",
        F / "train_kin_labels.npy",
        F / "val_input.npy",
        REVIEW / "net_events.json",
        REVIEW / "test_ids.json",
        REVIEW / "test_input.npy",
        REVIEW / "test_index.json",
        REVIEW / "tcn76/A_G.onnx",
        REVIEW / "target.json",
        REFIT / "corrected30.json",
        REFIT / "A_G.onnx",
        B / "stable_4200.pt",
        FEATURES / "clip.npz",
    ]
    files.extend(J / (key + "_index.json") for key in ["train", "val"])

    for key in ["train_clean", "train_stress"]:
        files.extend([S / (key + ".npy"), M / (key + "_raw.npy")])
    for key in ["val_clean", "val_stress", "observed"]:
        files.extend([S / (key + ".npy"), J / (key + ".npz")])
    for path in files:
        with path.open("rb") as f:
            if not f.read(1):
                raise ValueError(f"Empty: {path}")
    split = json.loads((F / "split.json").read_bytes())
    assert not set(split["train"]) & set(split["val"])
    for key, n in [("train", 273), ("val", 54)]:
        index = json.loads((J / (key + "_index.json")).read_bytes())
        assert len(index) == n and set(index) == set(split[key])
    test = set(json.loads((REVIEW / "test_index.json").read_bytes()))
    assert len(test) == 12 and test.isdisjoint(split["train"] + split["val"])
    assert test == set(json.loads((REFIT / "corrected30.json").read_bytes()))
    assert sha(C3) == "9ac08abe9f4541bbefb6eb75876a78c3ed9102ee4f6d341e5348e0b509c66efb"
    model, _ = load_model(CURRENT)
    output = model.run(None, {"tracks": np.zeros((1, 256, 13), dtype=np.float32)})
    assert [x.shape for x in output] == [(1, 256, 6), (1, 256, 3), (1, 256, 1)] and all(
        np.isfinite(x).all() for x in output
    )
    print(
        "Joint4 OK", len(files), "readable inputs; 273 train / 54 validation / 12 test"
    )


if __name__ == "__main__":
    main()
