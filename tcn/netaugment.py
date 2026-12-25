import json

import numpy as np
from base import frozen, infer
from models import joint_tcn
from netdata import collect
from paths import F, J, Y


def build():
    rng = np.random.default_rng(63101)
    ids = json.loads((J / "train_index.json").read_bytes())
    split = json.loads((F / "split.json").read_bytes())
    assert set(ids) == set(split["train"]) and not set(ids) & set(split["val"])
    seq = np.concatenate(
        [np.full(len(st), k) for k, (n, st) in enumerate(ids.values())]
    )
    x = np.load(Y / "train_input.npy", mmap_mode="r")
    y = np.load(F / "train_kin_labels.npy", mmap_mode="r")
    ex = []
    for i, a in enumerate(y):
        for z in np.flatnonzero(a[:, 0] > 0.5):
            if not 55 <= z <= 230 or x[i, z - 11 : z, 12].mean() < 0.8:
                continue
            prior = np.flatnonzero(a[:z, :2].max(1) > 0.5)
            if not len(prior):
                continue
            h = prior[-1]
            if not 12 <= z - h <= 55 or not a[h, 1]:
                continue
            ax, ay, bx, by, cx, cy, dx, dy = x[i, 0, 4:12]
            near = bx - ax
            far = cx - dx
            if near < 0.1 or far < 0.05:
                continue
            key = ((ay + by) * 0.5 * far + (cy + dy) * 0.5 * near) / (near + far)
            loss = abs(key - x[i, z, 1])
            if loss > 0.025:
                continue
            for r in range(5 if a[z, 7] else 2):
                ex.append([i, z, h, r])
    print("examples", len(ex), len(set(seq[np.array(ex)[:, 0]])))
    aug = x[np.array(ex)[:, 0]].copy()
    for a, (i, z, h, r) in zip(aug, ex):
        gap = rng.integers(0, 6)
        start = z - gap + 1
        # A complete loss at the net, often combined with a blind interval around the return.
        a[start : min(start + rng.integers(12, 55), 256), 12] = 0
        if rng.random() < 0.5 and not y[i, h, 6]:
            a[h - rng.integers(1, 8) : h + rng.integers(1, 4), 12] = 0
        # Resample jitter in visible point localization only.
        valid = a[:, 12] > 0.5
        a[valid, :2] += rng.normal(
            0, rng.uniform(0.0001, 0.0012), size=(valid.sum(), 2)
        )
        a[:] = joint_tcn.features(a[:, [0, 1, 12]], a[0, 4:12])
    which = np.array(ex)[:, 0]
    res = infer(frozen(), aug)
    collect("net", aug, res, y[which], seq[which])
    np.save("net_sources.npy", np.array(ex))


if __name__ == "__main__":
    build()
