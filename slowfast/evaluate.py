"""Run FP32 inference on six-class validation and matched eight-class camera hits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from common import CURRENT, DATA, Clips, get, image, make_aux, metrics
from infer import classify


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=CURRENT / "side2_tsm4.pt")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = make_aux(a.checkpoint).to(a.device).eval()
    for split in ["val", "joint_camera"]:
        rows = get(DATA / (split + ".json"))
        data = torch.utils.data.DataLoader(
            Clips(rows), batch_size=a.batch, num_workers=2
        )
        z = torch.cat([model(image(x.to(a.device))).cpu() for x, _ in data]).numpy()
        if not np.isfinite(z).all():
            raise ValueError("Non-finite predictions")
        y = np.asarray([r["y"] for r in rows])
        if split == "val":
            score = metrics(y, z[:, :6].argmax(1))
        else:
            mask = y >= 0
            ids = np.asarray(
                [classify(v, r["score"])["class_id"] for v, r in zip(z, rows)]
            )
            matched = ids[mask] == y[mask]
            score = dict(
                windows=len(rows),
                matched=int(mask.sum()),
                correct=int(matched.sum()),
                accuracy=float(matched.mean()),
                cm=np.bincount(y[mask] * 8 + ids[mask], minlength=64)
                .reshape(8, 8)
                .tolist(),
            )
        print(split, json.dumps(score))


if __name__ == "__main__":
    main()
