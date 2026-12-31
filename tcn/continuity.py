import torch
from torch import nn
from torch.nn import functional as F


def ahead(x, d):
    return F.max_pool1d(F.pad(x[:, None], (0, d), value=-999.0), d + 1, 1)[:, 0]


def behind(x, d):
    return F.max_pool1d(F.pad(x[:, None], (d, 0), value=-999.0), d + 1, 1)[:, 0]


def gate(x, a):
    # A bounded hole flanked by visible points on the same edge, with evidence of continued play.
    t = torch.arange(256, device=x.device, dtype=x.dtype)[None].expand_as(x[:, :, 0])
    live = a[:, :, 5]
    seen = x[:, :, 12] > 0.5
    L = behind(torch.where(seen, t, -500.0), 56)
    R = -ahead(torch.where(seen, -t, -500.0), 56)

    def get(v, i):
        return torch.gather(v, 1, i.clamp(0, 255).long())

    gap = R - L - 1
    edge = torch.zeros_like(seen)
    for c in (x[:, :, 0], 1 - x[:, :, 0], 1 - x[:, :, 1]):
        edge = edge | (
            (get(c, L) < 0.075)
            & (get(c, R) < 0.075)
            & (get(c, L - 3) - get(c, L) > 0.022)
            & (get(c, R + 3) - get(c, R) > 0.022)
        )
    u = behind(live, 16)
    v = ahead(live, 16)
    valid = (~seen) & (L >= 7) & (R < 249) & (gap >= 7) & (gap <= 40) & edge
    valid = (
        valid
        & (get(u, L) > 0.60)
        & (get(v, R) > 0.60)
        & (live > 0.33)
        & (get(a[:, :, 2], R) < 0.72)
    )
    # Collapse to the first re-entry and avoid suppressing a serve after dead time.
    return (R == t + 1) & valid


def flags(x, a):
    valid = gate(x, a)
    t = torch.arange(256, device=x.device, dtype=x.dtype)[None].expand_as(x[:, :, 0])
    live = a[:, :, 5]
    seen = x[:, :, 12] > 0.5
    l = behind(torch.where(seen, t, -500.0), 56)
    entry = valid.float()
    departure = ahead(torch.where(valid, -l, -500.0), 54) == -t
    pre = (ahead(departure.float(), 52) > 0) & (live > 0.45)
    post = (behind(entry, 78) > 0) & (live > 0.38)
    return torch.stack([pre, post, valid], 2)


class Adapter(nn.Module):
    def __init__(self, strength, hit, land, volley):
        super().__init__()
        self.strength = strength
        self.gains = [land, hit, volley]

    def forward(self, x, a):
        pre, post, link = flags(x, a).unbind(2)
        b, h, s, e, v, i = a.unbind(2)

        def odds(z, g):
            return z * g / (1.0 + (g - 1.0) * z)

        # retain start before the exit, retain end after re-entry
        st = torch.where(post & (s < 0.91), s * (1.0 - self.strength), s)
        en = torch.where(pre & (e < 0.95), e * (1.0 - self.strength), e)
        inner = torch.where(
            pre | post | link, i + (1.0 - i) * (0.62 * self.strength), i
        )
        return torch.stack(
            [
                odds(b, self.gains[0]),
                odds(h, self.gains[1]),
                st,
                en,
                odds(v, self.gains[2]),
                inner,
            ],
            2,
        )
