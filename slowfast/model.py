"""SlowFast R50 for eight ordered tennis frames, with PySlowFast-compatible keys."""

import torch
import torch.nn.functional as F
from torch import nn


class Stem(nn.Module):
    def __init__(self, width, t):
        super().__init__()
        self.conv = nn.Conv3d(
            3, width, (t, 7, 7), (1, 2, 2), (t // 2, 3, 3), bias=False
        )
        self.bn = nn.BatchNorm3d(width)

    def forward(self, x):
        return F.max_pool3d(
            F.relu(self.bn(self.conv(x))), (1, 3, 3), (1, 2, 2), (0, 1, 1)
        )


class Fuse(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv_f2s = nn.Conv3d(
            width, 2 * width, (5, 1, 1), (4, 1, 1), (2, 0, 0), bias=False
        )
        self.bn = nn.BatchNorm3d(2 * width)

    def forward(self, slow, fast):
        return torch.cat([slow, F.relu(self.bn(self.conv_f2s(fast)))], 1)


class Block(nn.Module):
    def __init__(self, n, width, t, stride):
        super().__init__()
        step = (1, stride, stride)
        if n != 4 * width or stride != 1:
            self.branch1 = nn.Conv3d(n, 4 * width, 1, step, bias=False)
            self.branch1_bn = nn.BatchNorm3d(4 * width)
        b = self.branch2 = nn.Module()
        b.a = nn.Conv3d(n, width, (t, 1, 1), padding=(t // 2, 0, 0), bias=False)
        b.a_bn = nn.BatchNorm3d(width)
        b.b = nn.Conv3d(width, width, (1, 3, 3), step, (0, 1, 1), bias=False)
        b.b_bn = nn.BatchNorm3d(width)
        b.c = nn.Conv3d(width, 4 * width, 1, bias=False)
        b.c_bn = nn.BatchNorm3d(4 * width)

    def forward(self, x):
        skip = self.branch1_bn(self.branch1(x)) if hasattr(self, "branch1") else x
        b = self.branch2
        x = F.relu(b.a_bn(b.a(x)))
        x = F.relu(b.b_bn(b.b(x)))
        return F.relu(skip + b.c_bn(b.c(x)))


class SlowFast(nn.Module):
    blocks = (3, 4, 6, 3)

    def __init__(self):
        super().__init__()
        self.register_buffer("slow_indices", torch.tensor([2, 4]), persistent=False)
        m = self.network = nn.Module()
        m.s1 = nn.Module()
        m.s1.pathway0_stem = Stem(64, 1)
        m.s1.pathway1_stem = Stem(8, 5)
        m.s1_fuse = Fuse(8)
        prev = 64
        for i, count in enumerate(self.blocks, 2):
            stage = nn.Module()
            setattr(m, f"s{i}", stage)
            for path in (0, 1):
                width = (8 if path else 64) * 2 ** (i - 2)
                n = prev // 8 if path else prev + prev // 4
                for j in range(count):
                    layer = Block(
                        n,
                        width,
                        3 if path or i >= 4 else 1,
                        2 if i > 2 and j == 0 else 1,
                    )
                    setattr(stage, f"pathway{path}_res{j}", layer)
                    n = 4 * width
            prev = 256 * 2 ** (i - 2)
            if i < 5:
                setattr(m, f"s{i}_fuse", Fuse(prev // 8))
        m.head = nn.Module()
        m.head.dropout = nn.Dropout(0.5)
        m.head.projection = nn.Linear(2304, 8)

    def forward(self, clips):
        m = self.network
        video = clips.transpose(1, 2).contiguous()
        slow = m.s1.pathway0_stem(video.index_select(2, self.slow_indices))
        fast = m.s1.pathway1_stem(video)
        for i, count in enumerate(self.blocks, 2):
            slow = getattr(m, f"s{i - 1}_fuse")(slow, fast)
            stage = getattr(m, f"s{i}")
            for j in range(count):
                slow = getattr(stage, f"pathway0_res{j}")(slow)
                fast = getattr(stage, f"pathway1_res{j}")(fast)
        both = torch.cat(
            [F.avg_pool3d(slow, (2, 7, 7)), F.avg_pool3d(fast, (8, 7, 7))], 1
        )
        return m.head.projection(m.head.dropout(both.flatten(1)))
