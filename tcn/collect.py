import numpy as np
import torch
import torch.nn.functional as fn
from paths import B, M, S
from torch import nn


def shift(x, d):
    if d > 0:
        return torch.cat([x[:, d:], x[:, -1:].expand(-1, d, -1)], 1)
    return torch.cat([x[:, :1].expand(-1, -d, -1), x[:, :d]], 1)


class Shape(nn.Module):
    def __init__(self):
        super().__init__()
        c = 48
        self.stem = nn.Conv1d(6 + 3 + 3 + 3 * 9, c, 1)
        self.layers = nn.ModuleList(
            [nn.Conv1d(c, c, 3, padding=d, dilation=d) for d in (1, 2, 4, 8, 4, 2, 1)]
        )
        self.head = nn.Sequential(nn.Conv1d(c, 32, 1), nn.SiLU(), nn.Conv1d(32, 3, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("units", torch.tensor([0.5, 0.35, 2.0]))

    def forward(self, x, s, y):
        features = [s, (x[:, :, :2] - 0.5) * 2, x[:, :, 12:13], y / (self.units * 5)]
        for d in (1, 4, 9):
            l = (y - shift(y, -d)) * (2 / d)
            r = (shift(y, d) - y) * (2 / d)
            features.extend([l, r, r - l])
        z = fn.silu(self.stem(torch.cat(features, 2).clamp(-5, 5).transpose(1, 2)))
        for layer in self.layers:
            z = z + fn.silu(layer(z))
        return y + self.head(z).transpose(1, 2) * self.units


def tensors(tag):
    x = np.load(S / (tag + ".npy"), mmap_mode="r")
    k = np.load(M / (tag + "_raw.npy"), mmap_mode="r")
    net = Shape().eval().cuda()
    net.load_state_dict(
        torch.load(B / "stable_4200.pt", map_location="cpu", weights_only=True)
    )
    for i in range(0, len(x), 384):
        t = slice(i, i + 384)
        a = torch.tensor(x[t], device="cuda")
        z = torch.tensor(k[t], device="cuda")
        b = net(a, z[:, :, :6], z[:, :, 6:9])
        yield torch.cat([a[:, :, :13], z[:, :, :9], b[:, :, 2:3]], -1), a
