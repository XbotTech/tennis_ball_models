"""Preflight the server inputs and read a single inference batch."""

import json

import numpy as np
from base import sha
from infer import load_model
from paths import C3, CURRENT, FEATURES, ROOT, B, F, J, M, S, U, Y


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
        U / "val_x.npy",
        B / "stable_4200.pt",
        FEATURES / "clip.npz",
    ]
    files.extend(J / (key + "_index.json") for key in ["train", "val"])
    files.extend(FEATURES / (key + "_feat.npy") for key in ["train", "aug", "net"])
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
    assert sha(C3) == "9ac08abe9f4541bbefb6eb75876a78c3ed9102ee4f6d341e5348e0b509c66efb"
    model, _ = load_model(CURRENT)
    output = model.run(None, {"tracks": np.zeros((1, 256, 13), dtype=np.float32)})
    assert [x.shape for x in output] == [(1, 256, 6), (1, 256, 3), (1, 256, 1)] and all(
        np.isfinite(x).all() for x in output
    )
    print("Joint4 OK", len(files), "readable inputs; 273 train / 54 validation")


if __name__ == "__main__":
    main()
