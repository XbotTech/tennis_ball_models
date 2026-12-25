import json
from pathlib import Path

import torch
import torch.nn.functional as F
from collect import tensors
from refiner_depth import Reset, pool, prev


def fields(z):
    return z[:, :, :13], z[:, :, 13:19], z[:, :, [19, 20, 22]], z[:, :, 19:22]


@torch.no_grad()
def dataset(model):
    xs = []
    ys = []
    gs = []
    valid = []
    for tag in ["train_clean", "train_stress"]:
        offset = 0
        for z, gt in tensors(tag):
            x, s, a, k = fields(z)
            features, scope = model.features(x, s, a, k)
            # Dense synthetic ground truth. Compare trajectories over the next nine
            # frames, supervising both position and depth velocity immediately after contact.
            d = gt[:, :, 15]

            def loss(y):
                r = y[:, :, 2] - d
                return r.abs() + 0.7 * (r - prev(r, 1)).abs()

            gain = loss(a) - loss(k)
            mean = F.avg_pool1d(F.pad(gain[:, None], (0, 8)), 9, 1)[:, 0]
            mask = (
                (gt[:, :, 23] > 0.5)
                & (s[:, :, 0] < 0.4)
                & (pool(s[:, :, 1], 8, 1) > 0.35)
                & (pool(s[:, :, 0], 22, 0) > 0.35)
            )
            mask = mask & (
                ((a[:, :, 2] - k[:, :, 2]).abs() > 0.2) | (torch.rand_like(d) < 0.055)
            )
            i, j = torch.where(mask)
            xs.append(features[i, j])
            ys.append(mean[i, j])
            gs.append(scope[i, j])
            valid.append((i + offset) % 7 == 0)
            offset += len(x)
    return tuple(torch.cat(a) for a in (xs, ys, gs, valid))


def fit():
    torch.manual_seed(2297)
    m = Reset().cuda()
    x, g, e, hold = dataset(m)
    y = (g > 0.12).float()
    choices = [torch.where(mask & ~hold)[0] for mask in [e, g > 0.12, g <= 0.12]]
    print(
        "all",
        len(x),
        "eligible",
        e.sum().item(),
        "hold",
        hold.sum().item(),
        "strata",
        [len(c) for c in choices],
    )
    opt = torch.optim.AdamW(m.parameters(), lr=0.004, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 850, 0.0003)
    for t in range(850):
        i = torch.cat(
            [
                c[torch.randint(len(c), (n,), device="cuda")]
                for n, c in zip([64, 96, 128], choices)
            ]
        )
        z = x[i] + 0.02 * torch.randn_like(x[i])
        score = m.net(z)[:, 0]
        loss = F.binary_cross_entropy_with_logits(score, y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        conf = m.net(x)[:, 0].sigmoid()
        v = (conf > 0.75) & hold & e
        info = dict(
            total=len(x),
            fit=int((~hold).sum()),
            holdout=int(hold.sum()),
            eligible=int((hold & e).sum()),
            triggered=int(v.sum()),
            better=int((v & (g > 0)).sum()),
            mean_loss_reduction=float(g[v].mean()),
        )
        print(info)
        Path("depth_fit.json").write_text(json.dumps(info, indent=2))
    torch.save(m.cpu().state_dict(), "depth.pt")


if __name__ == "__main__":
    fit()
