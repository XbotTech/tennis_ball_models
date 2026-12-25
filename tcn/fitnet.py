import numpy as np
import torch
import torch.nn.functional as fn
from torch import nn


class NetHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(36, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 2)
        )

    def forward(self, x):
        v = self.model(x)
        return v[..., 0], v[..., 1]


def eligible(f):
    # High-confidence approach from near court, lost very near the base of the net,
    # visible immediately before disappearance, velocity collapsing near the tape.
    return (
        (f[..., 0].abs() < 2.0)
        & (f[..., 1] > 0.5)
        & (f[..., 4] > 0.8)
        & (f[..., 6] > 0.65)
        & (f[..., 9] < -0.3)
        & (f[..., 11] > 0.65)
        & (f[..., 16] > 0.3)
        & (f[..., 20] > 0.2)
        & (f[..., 24].abs() < 0.4)
        & (f[..., 34] < -0.03)
        & (f[..., 15] < 0.75)
        & (f[..., 31] > 0.2)
    )


def fit():
    torch.manual_seed(5061)
    torch.set_num_threads(2)
    a = torch.tensor(
        np.concatenate([np.load(k + "_feat.npy") for k in ("train", "aug", "net")]),
        dtype=torch.float32,
    )
    x = a[:, :36]
    y = a[:, 36]
    z = a[:, 37]
    hold = a[:, 38].long() % 7 == 0
    m = NetHead()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.005)
    near = (x[:, 0].abs() < 2.5) & (x[:, 1] > 0.35) & (x[:, 16] > 0.25)
    pools = [
        torch.where((~hold) & sel)[0]
        for sel in [(y == 1), (y == 0), (y == 1) & near, (y == 0) & near]
    ]
    print(
        "train / held out",
        int((~hold).sum()),
        int(hold.sum()),
        "pools",
        list(map(len, pools)),
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1650, 0.00015)
    for step in range(1650):
        ids = torch.cat(
            [p[torch.randint(len(p), (n,))] for p, n in zip(pools, [100, 100, 64, 48])]
        )
        b = x[ids].clone()
        truth = y[ids]
        shift = z[ids]
        mod = (truth > 0.5) & (torch.rand(len(b)) < 0.6)
        for i in [8, 14, 15, 16, 17, 18, 28]:
            tmp = torch.rand(len(b))
            b[mod, i] = tmp[mod] if i != 16 else tmp[mod] * 0.6 + 0.35
        b += torch.randn_like(b) * 0.035
        logit, off = m(b)
        cls = fn.binary_cross_entropy_with_logits(logit, truth)
        time = (
            fn.smooth_l1_loss(off, shift, reduction="none") * truth
        ).sum() / truth.sum().clamp_min(1)
        loss = cls + 0.35 * time
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if step % 500 == 499:
            print(step + 1, round(cls.item(), 4), round(time.item(), 4))
    torch.save(m.state_dict(), "net.pt")
    with torch.no_grad():
        p, off = m(x)
        sel = hold & (y > 0.5)
        print("hold: timing MAE", float((off[sel] - z[sel]).abs().mean()))
        for k in ("train", "aug", "net"):
            a = np.load(k + "_feat.npy")
            f = torch.tensor(a[:, :36], dtype=torch.float32)
            p, off = m(f)
            p = p.sigmoid()
            g = eligible(f)
            ok = g & (p > 0.8)
            print(k, "scope", int(g.sum()), "active", int(ok.sum()))
            if k in ("train", "aug", "net"):
                lab = a[ok, 36]
                print("correct", lab.sum(), "wrong", len(lab) - lab.sum())
