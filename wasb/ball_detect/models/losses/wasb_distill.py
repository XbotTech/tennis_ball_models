"""Training-only dense supervision. All models see exactly the same augmented RGB."""
import torch
from ball_detect.models.wasb_checkpoint import from_state


# Historical Tennis-Ball EMA verified against the common 640 x 360 input.
_LEGACY_TENNIS_3 = "8a681fba576a10959f5014fb2a8426687db13ae6c9b54f62508f9d0cf0f4f375"


def load_guide(path, geometry, device, channels_last=False, frames=5):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("geometry") is None and frames == 3:
        # The historical Tennis-Ball artifact lacks geometry. Pin the exact verified file.
        from hashlib import sha256
        from pathlib import Path
        if (geometry != dict(width=640, height=360, halfpixel=True)
                or sha256(Path(path).read_bytes()).hexdigest() != _LEGACY_TENNIS_3):
            raise ValueError("Unexpected historical teacher or input geometry")
    elif ck.get("geometry") != geometry:
        raise ValueError(f"Teacher geometry mismatch in {path}")
    net = from_state(ck["model_ema"], frames_in=frames, frames_out=frames).to(device)
    if channels_last:
        net.to(memory_format=torch.channels_last)
    return net


@torch.no_grad()
def quality(maps, target):
    """Per-map trust. Require a global peak inside the GT disk or no peak on negatives."""
    peak = maps.amax((-2, -1))
    inside = (maps * target.clamp_min(0)).amax((-2, -1))
    positive = target.amax((-2, -1)) > 0
    valid = target[:, :, 0, 0] >= 0
    trust = torch.where(positive, (inside >= peak) & (peak > .5), peak <= .5)
    score = torch.where(positive, inside, 1. - peak)
    return (valid & trust) * score.float().pow(4)


@torch.no_grad()
def targets(teachers, x, target, guided):
    # Accumulate without keeping multiple networks' feature maps alive.
    total = torch.zeros_like(target, dtype=torch.float32)
    norm = total.new_zeros(target.shape[:2])
    for teacher in teachers:
        pred = teacher(x)[0].sigmoid().float()
        w = quality(pred, target) if guided else (target[:, :, 0, 0] >= 0).float()
        total.addcmul_(pred, w[..., None, None])
        norm.add_(w)
    return total / norm.clamp_min(1e-8)[..., None, None], norm > 0


def penalty(student, soft, target, keep):
    """Mean probability error over valid maps, restricted to foreground or response regions."""
    student = student.float()
    soft = soft.detach().float()
    active = (target > 0) | (soft > .1) | (student.detach() > .1)
    errors = ((student - soft).square() * active).mean((-2, -1))
    valid = target[:, :, 0, 0] >= 0
    return (errors * (keep & valid)).sum() / valid.sum().clamp_min(1)


def split_peer(state):
    """Keep training peer separate from the deployable student's state dict."""
    return {k:state.pop(k) for k in list(state) if k.startswith("peer.")}


@torch.no_grad()
def missed_targets(teachers, x, target, student):
    """Select only unambiguous teacher hits on labelled student non-detections.

    At radius 2.5, every point in a one-pixel dilation is within 2.5+sqrt(2)
    pixels of the center. Requiring all above-threshold pixels to be in this
    region bounds the error of any weighted component centroid by 4 pixels.
    """
    disk = target > 0
    missed = disk.any(dim=(-2, -1)) & (student.amax((-2, -1)) <= .5)
    allowed = torch.nn.functional.max_pool2d(target.float(), 3, 1, 1) > 0
    total = torch.zeros_like(target, dtype=torch.float32)
    norm = total.new_zeros(target.shape[:2])
    for teacher in teachers:
        pred = teacher(x)[0].sigmoid().float()
        inside = (pred * disk).amax((-2, -1))
        outside = ((pred > .5) & ~allowed).any(dim=(-2, -1))
        hit = (inside > .5) & (inside >= pred.amax((-2, -1))) & ~outside
        weight = (missed & hit) * inside.pow(4)
        total.addcmul_(pred, weight[..., None, None])
        norm.add_(weight)
    return total / norm.clamp_min(1e-8)[..., None, None], norm > 0


def missed_penalty(student, soft, target, keep):
    """Only raise under-confident foreground probabilities. Keep WBCE scale."""
    active = (target > 0) & keep[..., None, None]
    gap = (soft.detach().float() - student.float()).relu()
    valid = target[:, :, 0, 0] >= 0
    return (gap.square() * active).mean((-2, -1)).sum() / valid.sum().clamp_min(1)

@torch.no_grad()
def three_frame_missed_targets(teacher, x, target, student):
    """Align a frozen 3/3 teacher on real triplets to a 5/5 student's outputs.

    For positions 0,1,2,3,4 take 012[0],012[1],123[1],234[1],234[2].
    If an outer image was padded, use the corresponding edge of 123 instead.
    Credits only student non-detections on labelled positive frames.
    """
    if x.shape[1] != 15 or target.shape != student.shape or target.shape[1] != 5:
        raise ValueError("Expected five RGB frames and five target maps")
    valid = target[:, :, 0, 0] >= 0
    left, mid, right = [teacher(x[:, i:i+9])[0].sigmoid().float() for i in (0, 3, 6)]
    prob = torch.stack([left[:, 0], torch.where(valid[:, 0, None, None], left[:, 1], mid[:, 0]),
                        mid[:, 1], torch.where(valid[:, 4, None, None], right[:, 1], mid[:, 2]),
                        right[:, 2]], dim=1)
    disk = target > 0
    missed = valid & disk.any((-2, -1)) & (student.amax((-2, -1)) <= .5)
    # A component touching the GT disk is safe if every adjacent active pixel
    # lies within a one-pixel dilation. Reject any active outer ring pixel to
    # prevent a connected distractor pulling the centroid out of the 4 px radius.
    mask = disk.float()
    inner = torch.nn.functional.max_pool2d(mask, 3, 1, 1)
    outer = torch.nn.functional.max_pool2d(inner, 3, 1, 1)
    isolated = ~((prob > .5) & (outer > inner)).any((-2, -1))
    hit = ((prob > .5) & disk).any((-2, -1)) & isolated
    return prob, missed & hit
