"""Hit-conditioned learned reset for the merged model's post-bounce depth residual."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def pool(x, l, r):
    return F.max_pool1d(F.pad(x[:, None], (l, r)), l + r + 1, 1)[:, 0]


def prev(y, n):
    return torch.cat([y[:, :1].expand(-1, n), y[:, :-n]], 1)


def after(y, n):
    return torch.cat([y[:, n:], y[:, -1:].expand(-1, n)], 1)


class Reset(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def features(self, tracks, scores, xyz, base_xyz):
        k = base_xyz[:, :, 2]
        a = xyz[:, :, 2]
        b = scores[:, :, 0]
        h = scores[:, :, 1]
        hit = pool(h, 6, 1)
        bounce = pool(b, 20, 0)
        sign = torch.where(k > 0, -1.0, 1.0)
        v = (k - prev(k, 1)) * sign
        u = (a - prev(a, 1)) * sign
        dk = (a - k) * sign
        # Recover a continuous residual only after a genuine direction-changing
        # hit. Normal flight and corrections around the bounce itself pass unchanged.
        eligible = (
            (u > 1.6)
            & (dk > 1.0)
            & (hit > 0.65)
            & (bounce > 0.55)
            & (v > 0.05)
            & (v < 1.65)
            & (b < 0.2)
        )
        features = [
            u * 0.3,
            v,
            dk * 0.3,
            (prev(a, 1) - prev(k, 1)) * sign,
            hit,
            bounce,
            h,
            b,
            k.abs() / 12,
            (k - prev(k, 5)) * sign / 3,
            (k - prev(k, 3)) * sign / 2,
            tracks[:, :, 12],
            scores[:, :, 5],
            base_xyz[:, :, 1] / 2,
            (base_xyz[:, :, 1] - prev(base_xyz[:, :, 1], 3)),
            (tracks[:, :, 1] - prev(tracks[:, :, 1], 3)) * 15,
        ]
        for t in [2, 5, 9, 13]:
            features.extend(
                [(after(k, t) - k) * sign / t, (after(a, t) - a) * sign / t]
            )
        return torch.stack(features, 2).clamp(-4, 4), eligible


class DepthRefiner(Reset):
    def __init__(self):
        super().__init__()
        self.load_state_dict(
            torch.load(Path("depth.pt"), map_location="cpu", weights_only=True)
        )

    def forward(self, tracks, scores, xyz, motion_hit, base_xyz):
        feat, eligible = self.features(tracks, scores, xyz, base_xyz)
        conf = self.net(feat).squeeze(-1).sigmoid()
        reset = torch.where(eligible & (conf > 0.75), conf, torch.zeros_like(conf))
        w = pool(reset, 10, 0)
        fade = pool(reset, 15, 0)
        blend = 0.85 * w + 0.15 * fade
        z = xyz[:, :, 2] + blend * (base_xyz[:, :, 2] - xyz[:, :, 2])
        return torch.cat([xyz[:, :, :2], z.unsqueeze(-1)], 2)
