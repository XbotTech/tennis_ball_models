import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as fn
from model import SlowFast

DEFAULT = Path("/mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog")
ROOT = Path(os.environ.get("SLOWFAST_ROOT", DEFAULT)).expanduser().resolve()
DATA = ROOT / "experiments/20261224_action6_side"
CURRENT = ROOT / "current/models"
INIT = ROOT / "outputs/crop64_earlyreg_20261110/01_contiguous_earlyreg/best_trained.pt"
CLASSES = ["FH Topspin", "FH Slice", "FH Flat", "BH Topspin", "BH Slice", "BH Flat"]
LABELS = ["FH Volley", *CLASSES[:3], "BH Volley", *CLASSES[3:]]
cfg = dict(
    init=str(INIT),
    init_sha256="71654df87ac14aaf2bff6dea067a5329c0141cd965378e251f93752358bcfe97",
    slow_indices=[2, 4],
    dropout=0.5,
    classes=CLASSES,
)


def get(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def seed(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    torch.cuda.manual_seed_all(n)


def checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def make_aux(path=None):
    model = SlowFast()
    if path is None:
        if sha(INIT) != cfg["init_sha256"]:
            raise ValueError("Incorrect initialization checkpoint")
        state = torch.load(INIT, map_location="cpu", weights_only=True)["model"]
        # Convert the old side + technique projection into six groundstrokes and two sides.
        prefix = "network.head.projection."
        for key in ("weight", "bias"):
            del state[prefix + "hit." + key]
            z = state.pop(prefix + "tasks." + key)
            state[prefix + key] = torch.cat(
                [(z[:2, None] + z[None, 3:6]).flatten(0, 1), z[:2]], 0
            )
    else:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["config"]["classes"] != CLASSES:
            raise ValueError("Unexpected label order")
        state = ck["model"]
    model.load_state_dict(state, strict=True)
    return model


def locate(name):
    p = Path(name)
    if not p.is_absolute():
        return DATA / p
    return ROOT / p.relative_to(DEFAULT) if p.is_relative_to(DEFAULT) else p


class Clips:
    def __init__(self, rows):
        self.rows = rows
        self.files = {
            p: np.load(locate(p), mmap_mode="r") for p in {v["file"] for v in rows}
        }

    def __getitem__(self, k):
        row = self.rows[k]
        return self.files[row["file"]][row["index"]].copy(), k

    def __len__(self):
        return len(self.rows)


def image(x):
    return (
        (
            x.permute(0, 1, 4, 2, 3).float() / 255
            - x.new_tensor([0.485, 0.456, 0.406], dtype=torch.float).view(1, 1, 3, 1, 1)
        )
        / x.new_tensor([0.229, 0.224, 0.225], dtype=torch.float).view(1, 1, 3, 1, 1)
    ).contiguous()


def metrics(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    cm = np.bincount(y * 6 + p, minlength=36).reshape(6, 6)
    return dict(
        n=len(y),
        correct=int((p == y).sum()),
        accuracy=float((p == y).mean()),
        macro_f1=float((2 * cm.diagonal() / (cm.sum(1) + cm.sum(0)).clip(1)).mean()),
        side=float((y // 3 == p // 3).mean()),
        stroke=float((y % 3 == p % 3).mean()),
        cm=cm.tolist(),
    )


def targets(rows, weights, tsm_weight):
    assert np.isfinite(tsm_weight) and tsm_weight > 0
    assert {r["source"] for r in rows} == {"train", "full_train"}
    ys = np.array([r["y"] for r in rows])
    w = weights[ys]
    src = np.array([tsm_weight if r["source"] == "train" else 1.0 for r in rows])
    # Keep the total loss mass fixed while changing the TSM/full-match ratio.
    norm = w.sum() / np.dot(w, src)
    mass = torch.tensor(w * src * norm, dtype=torch.float32)[:, None]
    lab = (fn.one_hot(torch.from_numpy(ys), 6).float() * 0.97 + 0.03 / 6) * mass
    assert torch.isclose(lab.sum(), torch.tensor(w.sum(), dtype=torch.float32))
    return lab, float(norm)
