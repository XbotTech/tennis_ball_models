from pathlib import Path

import torch
from fitnet import NetHead, eligible
from netdata import Evidence, delays, post, pre
from torch import nn


class NetFinish(nn.Module):
    def __init__(self):
        super().__init__()
        self.desc = Evidence()
        self.head = NetHead()
        self.head.load_state_dict(
            torch.load(Path("net.pt"), map_location="cpu", weights_only=True)
        )

    def forward(self, tracks, scores, xyz, motion_hit):
        t = self.desc.t.expand_as(scores[:, :, 0])
        b, h, s, end, v, inside = scores.unbind(2)
        valid, ht, sb, f = self.desc(tracks, scores, xyz, motion_hit)
        prob, shift = self.head(f)
        conf = prob.sigmoid()
        scope = valid & eligible(f) & (conf > 0.8)
        weight = torch.where(scope, conf, torch.zeros_like(conf))
        # At weak peaks the estimated time to the bottom of the net is a second clock.
        # Use only descending, low shots, and stop extrapolation after 5 frames.
        z = f[:, :, 21]
        dz = f[:, :, 34]
        plane = (5 * z / (-dz).clamp_min(0.05)).clamp(0, 5)
        weak = (f[:, :, 16] < 0.72) & (z > 0) & (z + dz < 0) & (f[:, :, 0] > 0)
        dt = torch.where(weak, 0.7 * plane + 0.3 * shift, shift).clamp(0, 5).round()
        at = t + dt
        # A return can follow a bounce with intervening missing XY. Preserve the original hit peak.
        was_bounce = delays(sb, ht - 6)
        prior = (
            (was_bounce >= 0)
            & (ht - was_bounce < 38)
            & (f[:, :, 7] < 0.5)
            & (f[:, :, 13] > 0.7)
        )
        start = torch.where(prior, was_bounce, ht)
        # Nearest eligible ending preceding the next gap. All changes are per-window.
        future = 256 - post(torch.where(scope, 256 - t, torch.zeros_like(t)), 92)
        past = pre(torch.where(scope, t + 1, torch.zeros_like(t)), 7) - 1
        tail = torch.where((past >= 0) & (t <= delays(at, past) + 2), past, future)
        good = (tail >= 0) & (tail <= 255)
        w = torch.where(good, delays(weight, tail), torch.zeros_like(t))
        first = delays(start, tail)
        last = delays(at, tail)
        bridge = torch.where((t >= first) & (t <= last), w, torch.zeros_like(w))
        terminal = w * torch.exp(-0.5 * ((t - last) / 1.25) ** 2)
        inside = inside + (1.0 - inside) * bridge
        end = end * (1.0 - bridge * (t < last).float())
        end = end + (1.0 - end) * terminal
        b = torch.maximum(b, 0.975 * terminal)
        return torch.stack([b, h, s, end, v, inside], 2)
