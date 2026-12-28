"""Optional peak constraints for binary ball targets, scaled like pixel-mean WBCE."""
import math
import torch
from torch import nn

class PeakLoss(nn.Module):
    def __init__(self, mode, topk, weight, floor=0.60):
        super().__init__()
        if mode not in ("empty_background", "weak_target"):
            raise ValueError(mode)
        if not (int(topk) == topk and topk > 0 and math.isfinite(weight) and weight > 0 and 0 < floor < 1):
            raise ValueError((topk, weight, floor))
        self.mode, self.k, self.weight, self.floor = mode, int(topk), weight, floor

    def forward(self, pred, target):
        if pred.ndim != 4 or pred.shape != target.shape:
            raise ValueError((pred.shape, target.shape))
        p = pred.flatten(2)
        y = target.flatten(2)
        if self.mode == "empty_background":
            # Extra negative focal terms on top k pixels of explicitly empty maps.
            # Clamp below 1 before the log, including for rounded AMP predictions.
            peaks = p.topk(self.k, dim=-1, sorted=False).values.float()
            neg = -peaks.square() * torch.log((1.0 - peaks).clamp_min(1e-7))
            per_map = neg.sum(-1) * (y.amax(-1) == 0)
        else:
            # Do not move the peak outside the GT disk or include empty maps.
            inside = y > .5
            peaks = p.masked_fill(~inside, 0.).topk(self.k, dim=-1, sorted=False).values.float()
            count = inside.sum(-1).clamp(max=self.k)
            mean = peaks.sum(-1) / count.clamp_min(1).float()
            per_map = (self.floor - mean).relu().square() * (count > 0)
        return self.weight * per_map.mean() / p.shape[-1]
