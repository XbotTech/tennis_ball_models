import json

import numpy as np
import torch
import torch.nn.functional as fn
from base import frozen, infer
from paths import F, J, Y
from torch import nn


def grid(a, t):
    return torch.gather(a, 1, t)


def delays(a, i):
    return grid(a, i.clamp(0, 255).long())


def pre(a, n):
    return fn.max_pool1d(fn.pad(a[:, None], (n, 0), value=0.0), n + 1, 1)[:, 0]


def post(a, n):
    return fn.max_pool1d(fn.pad(a[:, None], (0, n), value=0.0), n + 1, 1)[:, 0]


def avg(a, n):
    return fn.avg_pool1d(fn.pad(a[:, None], (n - 1, 0), value=0.0), n, 1)[:, 0]


def line(x):
    # Pinhole projection of tennis net foot. Width-weighted interpolation at midcourt.
    ax, ay, bx, by, cx, cy, dx, dy = x[:, :, 4:12].unbind(2)
    near = (bx - ax).clamp(0.01, 4.0)
    far = (cx - dx).clamp(0.01, 4.0)
    row = (ay + by) * 0.5 * far + (cy + dy) * 0.5 * near
    skew = ((by - ay) + (cy - dy)) / (near + far)
    return row / (near + far) + skew * (x[:, :, 0] - (ax + bx + cx + dx) * 0.25)


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("t", torch.arange(256).float()[None, :])

    def forward(self, x, score, xyz, m):
        t = self.t.expand_as(x[:, :, 0])
        b, h, sta, end, vol, inside = score.unbind(-1)
        u, y, d = xyz.unbind(-1)
        vis = x[:, :, 12]
        px = x[:, :, 0]
        py = x[:, :, 1]

        def ago(a, i):
            return delays(a, t - i)

        def at(a, i):
            return delays(a, t + i)

        hit = (h == post(pre(h, 4), 4)) & (h > 0.52)
        ht = pre(hit.float() * (t + 1), 55) - 1

        def contact(a):
            return delays(a, ht)

        since = t - ht
        cut = (vis > 0.5) & (at(post(vis, 7), 1) < 0.5) & (t < 247) & (t >= 18)
        geom = (line(x) - py) * 100
        delta = py - ago(py, 4)
        trend = px - ago(px, 4)
        drive = ago(px, 7) - ago(px, 12)
        pk_b = at(post(b, 10), -3)
        pk_d = pre(d, 10)
        peak_m = pre(m[:, :, 0], 50)
        oldhit = delays(pre(h, 36), ht - 7)
        oldbounce = delays(pre(b, 36), ht - 6)
        since_b = (
            pre(((b == post(pre(b, 4), 4)) & (b > 0.64)).float() * (t + 1), 36) - 1
        )
        desc = [
            geom,
            delta * 100,
            trend.abs() * 100,
            drive.abs() * 20,
            avg(vis, 10),
            since / 30,
            contact(h),
            contact(sta),
            contact(end),
            contact(d) / 10,
            contact(y) / 3,
            contact(m[:, :, 0]),
            oldhit,
            oldbounce,
            inside,
            avg(inside, 20),
            pk_b,
            end,
            sta,
            vol,
            pk_d / 5,
            d / 3,
            at(d, 3) / 3,
            at(d, 6) / 3,
            y,
            ago(y, 7),
            ago(y, 13),
            peak_m,
            contact(vis),
            pre(vol, 7),
            (ago(py, 7) - ago(py, 13)) * 20,
            (ago(px, 7) - ago(px, 16)).abs() * 10,
            (u - ago(u, 5)),
            (py - ago(py, 2)) * 200,
            (at(d, 5) - d) / 3,
            (px - ago(px, 7)).abs() * 50,
        ]
        f = torch.stack(desc, -1).clamp(-5, 5)
        valid = cut & (ht >= 0) & (since >= 10) & (since <= 52)
        return valid, ht, since_b, f


def collect(tag, x, a, labels=None, seq=None):
    rows = []
    mod = Evidence().cuda().eval()
    for i in range(0, len(x), 128):
        X = torch.tensor(x[i : i + 128], device="cuda")
        A = torch.tensor(a[i : i + 128], device="cuda")
        valid, ht, sb, f = mod(X, A[:, :, :6], A[:, :, 6:9], A[:, :, 9:])
        r, c = torch.where(valid)
        off = (r + i).cpu().numpy()
        h = ht[r, c].cpu().numpy().astype(int)
        g = f[r, c].cpu().numpy()
        pos = c.cpu().numpy()
        if labels is not None:
            lab = labels[off]
            b = np.stack(
                [
                    lab[np.arange(len(r)), (pos + k).clip(0, 255), 0]
                    for k in range(-3, 9)
                ],
                1,
            )
            finish = np.stack(
                [
                    lab[np.arange(len(r)), (pos + k).clip(0, 255), 7]
                    for k in range(-3, 9)
                ],
                1,
            )
            hi = np.stack(
                [lab[np.arange(len(r)), (h + k).clip(0, 255), 1] for k in range(-4, 5)],
                1,
            )
            positive = (b * finish).max(1) * hi.max(1)
            delta = (b * finish).argmax(1) - 3
            rows.append(np.column_stack([g, positive, delta, seq[off], off, pos, h]))
        else:
            rows.append(np.column_stack([g, off, pos, h]))
    arr = np.concatenate(rows)
    np.save(tag + "_feat.npy", arr)
    print(tag, len(arr))
    f = arr.T
    pick = (
        (f[0] > -1)
        & (f[0] < 2.5)
        & (f[1] > 0.5)
        & (f[4] > 0.75)
        & (f[6] > 0.65)
        & (f[16] > 0.25)
    )
    print("close", int(pick.sum()))
    if labels is not None:
        print("positive", sum(arr[pick, 36]), "all", sum(arr[:, 36]))


def prepare():
    net = frozen()
    for name, x in [
        ("train", np.load(Y / "train_input.npy", mmap_mode="r")),
        ("aug", np.load(Y / "train_aug.npz")["x"]),
    ]:
        np.save(name + "_j3.npy", infer(net, x))
    del net
    ids = json.loads((J / "train_index.json").read_bytes())
    sp = json.loads((F / "split.json").read_bytes())
    assert (
        set(ids) == set(sp["train"])
        and len(ids) == 273
        and not set(ids) & set(sp["val"])
    )
    assert len(sp["val"]) == 54
    ix = np.concatenate([np.full(len(st), k) for k, (n, st) in enumerate(ids.values())])
    lab = np.load(F / "train_kin_labels.npy", mmap_mode="r")
    aug = np.load(Y / "train_aug.npz")
    for name, x, labels, seq in [
        ("train", np.load(Y / "train_input.npy", mmap_mode="r"), lab, ix),
        ("aug", aug["x"], lab[aug["source"]], ix[aug["source"]]),
    ]:
        collect(name, x, np.load(name + "_j3.npy", mmap_mode="r"), labels, seq)
