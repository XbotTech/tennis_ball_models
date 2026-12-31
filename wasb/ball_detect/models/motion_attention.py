"""WASB five-frame spatial attention and masked foreground/background losses."""
import torch
from torch import nn
from torch.nn import functional as F
from .losses.wbce import wbce_loss


class MotionAttention(nn.Module):
    def __init__(self, high_resolution=False):
        super().__init__()
        self.high_resolution = high_resolution
        # Distinct checkpoint key, including when the model is restored without a config.
        if high_resolution:
            self.register_buffer("raw_pairs", torch.tensor(True))
        self.encoder = nn.Sequential(
            nn.Conv2d(9,16,3,padding=1,bias=False), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16,16,3,padding=1,bias=False), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16,5,1))
        # Initial attention is neutral for every frame, preserving U exactly.
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.constant_(self.encoder[-1].bias, -3.5)

    def forward(self, pairs):
        if pairs.shape[1] != 4:
            raise ValueError("Need four adjacent differences")
        # The first and last frames never borrow context from a different window.
        evidence = torch.cat((pairs[:,:1], torch.minimum(pairs[:,:3], pairs[:,1:]), pairs[:,3:]), 1)
        logits = self.encoder(torch.cat((pairs,evidence),1))
        prob = logits.sigmoid()
        prior = torch.full_like(prob[:,:1],-3.5).sigmoid()
        gain = 1 + .75 * (prob.amax(1,keepdim=True) - prior)
        return gain, prob


def motion_objective(prob, target, valid):
    per = wbce_loss(prob.float(),target.clamp_min(0),reduce=False,positive_weight=3.)
    return (per*valid).sum()/valid.sum().clamp_min(1)


def hard_background(pred, target, valid):
    # Only mine up to eight local peaks per map outside the labelled disk plus a
    # six-pixel margin. Supervise their scores, without changing the sampling mix.
    score = pred.detach().flatten(0,1).unsqueeze(1)
    outside = F.max_pool2d(target.clamp_min(0).flatten(0,1).unsqueeze(1),13,1,6)==0
    peaks = (score==F.max_pool2d(score,5,1,2)) & outside & (score>.1)
    top, idx = torch.topk((score*peaks).flatten(1),8,dim=1)
    p = pred.flatten(0,1).flatten(1).gather(1,idx).float()
    loss = -p.square()*torch.log((1-p).clamp_min(1e-7))*(top>0)
    return (loss.sum(1)*valid.flatten()).sum()/(valid.sum().clamp_min(1)*pred.shape[-2]*pred.shape[-1])
