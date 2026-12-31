"""Shared YOLO26 features and an independent subpixel heatmap branch for the net posts."""

import torch
from torch import nn
from torch.nn import functional as F


def conv(i, o, k=3):
    return nn.Sequential(
        nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU()
    )


class Posts(nn.Module):
    def __init__(self):
        super().__init__()
        self.short = conv(256, 32, 1)
        self.mid = conv(512, 64, 1)
        self.p3 = conv(256, 64, 1)
        self.p4 = conv(512, 32, 1)
        self.fuse = nn.Sequential(conv(160, 96), conv(96, 64), conv(64, 48))
        self.fine = nn.Sequential(conv(80, 48), conv(48, 32), nn.Conv2d(32, 6, 1))
        with torch.no_grad():
            self.fine[-1].bias[:2].fill_(-5.0)
        y, x = torch.meshgrid(torch.arange(112), torch.arange(192), indexing="ij")
        self.register_buffer("grid", torch.stack([x, y]).float()[None] + 0.5)

    def forward(self, shallow, mid, p3, p4):
        z = self.fuse(
            torch.cat(
                (
                    self.mid(mid),
                    self.p3(p3),
                    F.interpolate(self.p4(p4), scale_factor=2.0, mode="nearest"),
                ),
                1,
            )
        )
        return self.fine(
            torch.cat(
                (
                    self.short(shallow),
                    F.interpolate(z, scale_factor=2.0, mode="nearest"),
                ),
                1,
            )
        )

    def loss(self, y, xy, visible):
        logits = y[:, :2].float()
        target = xy[:, :, :, None, None] / 4 - self.grid
        r2 = (target**2).sum(2)
        t = torch.exp(-0.5 * r2 / 1.15**2) * visible[..., None, None]
        prob = logits.sigmoid()
        heat = (
            (prob - t).abs().square()
            * F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        ).sum() / len(y)
        offset = y[:, 2:].float().reshape(len(y), 2, 2, 112, 192)
        loc = (
            F.smooth_l1_loss(offset, target, reduction="none", beta=0.35).sum(2) * t
        ).sum() / t.sum().clamp_min(1)
        return heat + 5 * loc

    def decode(self, y):
        b = y.shape[0]
        heat = y[:, :2].float().sigmoid().flatten(2)
        v, idx = heat.max(2, keepdim=True)
        raw = (y[:, 2:].float().reshape(b, 2, 2, 112, 192) + self.grid).flatten(3)
        pts = (
            torch.gather(raw, 3, idx.unsqueeze(2).expand(-1, -1, 2, -1)).squeeze(3) * 4
        )
        one = torch.ones_like(v[:, :1])
        cls = torch.cat((one * 16, one * 17), dim=1)
        return torch.cat((pts - 12, pts + 12, v, cls, pts, torch.ones_like(v)), 2)


def features(m, x):
    keep = {}
    for i, layer in enumerate(m.model):
        if i == 20:
            break
        if layer.f != -1:
            x = (
                [x if j == -1 else keep[j] for j in layer.f]
                if isinstance(layer.f, list)
                else keep[layer.f]
            )
        x = layer(x)
        if i in (2, 4, 6, 10, 13, 16, 19):
            keep[i] = x
    return tuple(keep[k] for k in (2, 4, 16, 19))
