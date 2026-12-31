import json
from pathlib import Path

import numpy as np
import torch
from netdata import line
from paths import REVIEW, F, J
from torch import nn
from torch.nn import functional as fn


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        width = 48
        self.stem = nn.Conv1d(27, width, 1)
        self.units = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d),
                nn.BatchNorm1d(width),
                nn.SiLU(),
                nn.Dropout1d(0.085),
                nn.Conv1d(width, width, 1),
            )
            for d in [1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1]
        )
        self.out = nn.Sequential(
            nn.Conv1d(width, 40, 1), nn.SiLU(), nn.Conv1d(40, 7, 1)
        )

    def forward(self, x, a):
        xy = x[:, :, :2]
        vel = x[:, :, 2:4]
        d = vel - torch.cat([vel[:, :1], vel[:, :-1]], dim=1)
        net = (line(x) - x[:, :, 1]).unsqueeze(-1)
        base = torch.cat(
            [
                (a[:, :, :6] - 0.5) * 2,
                a[:, :, 6:7] / 6,
                a[:, :, 7:8] / 2,
                a[:, :, 8:9] / 12,
                a[:, :, 9:10] * 2 - 1,
            ],
            2,
        )
        if self.training:
            base = (
                base * (torch.rand((len(x), 1, 10), device=x.device) > 0.18)
                + torch.randn_like(base) * 0.064
            )
        f = torch.cat(
            [
                (xy - 0.5) * 3,
                vel * 40,
                d * 55,
                (x[:, :, 4:12] - 0.5) * 2,
                x[:, :, 12:13],
                net * 20,
                vel.abs().sum(-1, keepdim=True) * 35,
                base,
            ],
            -1,
        )
        z = self.stem(f.clamp(-4, 4).transpose(1, 2))
        for layer in self.units:
            z = z + layer(z)
        return self.out(z).transpose(1, 2)


def load(p):
    return json.loads(Path(p).read_bytes())


def labels():
    keys = load(J / "train_index.json")
    gt = load(F / "target.json")
    fault = load(REVIEW / "net_events.json")
    assert set(keys) == set(load(F / "split.json")["train"]) and not set(keys) & set(
        load(REVIEW / "test_ids.json")
    )
    ys = []
    for i, (n, ss) in keys.items():
        a = np.zeros((n, 10), "f")
        a[:, 7] = 1
        a[:, 8] = int(i.startswith("fullmatch_"))
        for f, e, c in gt[i]["events"]:
            a[f, int(e == "hit")] = 1
            if e == "hit" and len(c) == 1 and c[0] not in ["Hit", ""]:
                a[f, 4] = int("Volley" in c[0])
                a[f, 9] = 1
        for l, r in gt[i]["rallies"]:
            a[l, 2] = 1
            a[r, 3] = 1
            a[l : r + 1, 5] = 1
        for f in fault.get(i, []):
            a[f, 6] = 1
        ix = np.array(ss)[:, None] + np.arange(256)
        ys.append(a[ix.clip(0, n - 1)] * (ix < n)[:, :, None])
    return np.concatenate(ys)


def train():
    torch.set_num_threads(2)
    torch.manual_seed(7631)
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    tcn = TCN().to(dev)
    X, A = [
        torch.as_tensor(np.load(p), device=dev)
        for p in [F / "train_input.npy", "new_train.npy"]
    ]
    y = labels()
    ends = np.flatnonzero((y[:, :, [2, 3, 6]] > 0).any((1, 2)))
    pos = np.flatnonzero(y[:, :, :2].any((1, 2)))
    fault = np.flatnonzero(y[:, :, 6].any(1))
    print("train windows", len(X), len(ends), len(pos), len(fault), flush=True)
    groups = [
        torch.as_tensor(k, device=dev) for k in (pos, ends, fault, np.arange(len(X)))
    ]
    Y = torch.as_tensor(y, device=dev)
    sigma = torch.tensor(
        [1.25, 1.35, 2.0, 2.0, 1.8, 1.0, 1.6, 1.0, 1.0, 1.8], device=dev
    )
    kern = torch.exp(
        -0.5 * (torch.arange(-5, 6, device=dev)[None, :] / sigma[:, None]) ** 2
    )[:, None]

    def targets(u):
        v = (
            fn.conv1d(u.transpose(1, 2), kern, padding=5, groups=10)
            .transpose(1, 2)
            .clamp(0, 1)
        )
        v[:, :, 5] = u[:, :, 5]
        return v

    def bce(z, q):
        return fn.binary_cross_entropy_with_logits(z, q, reduction="none")

    opt = torch.optim.AdamW(tcn.parameters(), lr=0.002, weight_decay=0.015, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.002, total_steps=2400, pct_start=0.08
    )
    for step in range(1, 2401):
        ix = torch.cat(
            [
                g[torch.randint(len(g), (cnt,), device=dev)]
                for g, cnt in zip(groups, [36, 22, 6, 32])
            ]
        )
        u = Y[ix]
        truth = targets(u)
        a = A[ix]
        x = X[ix]
        logits = tcn(x, a)
        mask = u[:, :, 7]
        first = truth[:, :, :2]
        ls = fn.softplus(-logits[:, :, :2]) * first * 14 + fn.softplus(
            logits[:, :, :2]
        ) * (1 - first)
        inside = bce(logits[:, :, 5], truth[:, :, 5])
        role = bce(logits[:, :, 2:4], truth[:, :, 2:4])
        vol = bce(logits[:, :, 4], truth[:, :, 4])
        ev = first.sum(2).clamp_max(1.0)
        rolewt = torch.stack([first[:, :, 1], ev], 2)
        loss = (
            (ls * mask[:, :, None]).mean()
            + 0.34 * (inside * mask).mean()
            + 0.32 * (role * rolewt).sum() / rolewt.sum().clamp_min(1)
            + 0.075 * (vol * truth[:, :, 9]).sum() / truth[:, :, 9].sum().clamp_min(1)
        )
        nt = truth[:, :, 6]
        loss = (
            loss
            + 0.25
            * (
                (
                    fn.softplus(-logits[:, :, 6]) * nt * 30
                    + fn.softplus(logits[:, :, 6]) * (1 - nt)
                )
                * u[:, :, 8]
            ).mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(tcn.parameters(), 2.0)
        opt.step()
        sch.step()
        if step % 200 == 0:
            print(step, loss.item(), flush=True)
        if step in (800, 1600, 2400):
            torch.save(tcn.state_dict(), f"temporal{step}.pt")


class TemporalCorrection(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.head = TCN()
        self.head.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cpu")
        )

    def forward(self, x, s, xyz, m):
        h = self.head(x, torch.cat([s, xyz, m], 2)).sigmoid()
        b, t, sta, end, vol, inside = s.unbind(2)
        pb, _, _, pe, _, pi, pn = h.unbind(2)
        fault = fn.max_pool1d(fn.pad(pn.unsqueeze(1), (16, 1)), 18, 1).squeeze(1)
        protect = (fault > 0.54) & (pb > 0.60) & (pe > 0.4) & (b > 0.12)
        b = torch.where(protect, torch.maximum(b, pb), b)
        end = torch.where(protect, torch.maximum(end, pe), end)
        inside = torch.where(protect, torch.maximum(pi, inside), inside)
        return torch.stack([b, t, sta, end, vol, inside], 2)
