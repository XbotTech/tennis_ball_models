"""Reproduce the two Joint4 training stages in a new run directory."""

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
        help="Recompute net features and occlusion augmentation from the original windows.",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA device")
    files = [C3, B / "stable_4200.pt", FEATURES / "clip.npz", F / "split.json"]
    for name in ["train_clean", "train_stress"]:
        files.extend([S / (name + ".npy"), M / (name + "_raw.npy")])
    cache = ["train_feat.npy", "aug_feat.npy", "net_feat.npy"]
    if args.rebuild_features:
        files.extend(
            [
                F / "train_kin_labels.npy",
                J / "train_index.json",
                Y / "train_input.npy",
                Y / "train_aug.npz",
            ]
        )
    else:
        files.extend(FEATURES / name for name in cache)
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

    if args.rebuild_features:
        import netaugment
        import netdata

        netdata.prepare()
        netaugment.build()
    else:
        for name in cache:
            Path(name).symlink_to(FEATURES / name)
    fitnet.fit()
    fit_depth.fit()
    export.build("joint4")
    print(out / "joint4/A_G.onnx")


if __name__ == "__main__":
    main()
