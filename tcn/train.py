"""Train Joint4 and the temporal correction, then export the release graph in a new run directory."""

import argparse
import json
import os
from pathlib import Path

import torch
from paths import C3, FEATURES, B, F, J, M, S, Y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rebuild-features",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA device")
    files = [C3, B / "stable_4200.pt", FEATURES / "clip.npz", F / "split.json"]
    for name in ["train_clean", "train_stress"]:
        files.extend([S / (name + ".npy"), M / (name + "_raw.npy")])

    files.extend(
        [
            F / "train_kin_labels.npy",
            J / "train_index.json",
            Y / "train_input.npy",
            Y / "train_aug.npz",
        ]
    )
    for p in files:
        if not p.is_file():
            raise FileNotFoundError(p)
    split = json.loads((F / "split.json").read_bytes())
    assert (
        len(split["train"]) == 273
        and len(split["val"]) == 54
        and not set(split["train"]) & set(split["val"])
    )
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    torch.set_num_threads(2)
    import export
    import fit_depth
    import fitnet
    import netaugment
    import netdata

    netdata.prepare()
    netaugment.build()
    fitnet.fit()
    fit_depth.fit()
    export.build("joint4")
    import numpy as np
    from base import infer, session
    from release import build_release, build_temporal
    from temporal import train

    base_model = out / "joint4/A_G.onnx"
    outputs = infer(
        session(base_model, True), np.load(Y / "train_input.npy", mmap_mode="r")
    )
    np.save("new_train.npy", outputs)
    del outputs
    train()
    prior = build_temporal(base_model, out / "temporal2400.pt", out)
    build_release(prior, out / "release")
    print(out / "release/A_G.onnx")


if __name__ == "__main__":
    main()
