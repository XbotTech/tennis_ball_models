"""Float-equivalent deployment rewrites for the RGB WASB checkpoint family."""
import copy
import torch
from torch import nn

MOTION_SCALE = 2.5


@torch.no_grad()
def temporal_4d(stem, channels):
    """Apply the shared encoder to all frames, then fold signed differences into mix."""
    shared = torch.nn.utils.fusion.fuse_conv_bn_eval(stem.encode[0], stem.encode[1])
    mix = copy.deepcopy(stem.mix)
    old = mix[0]
    block = shared.out_channels
    frames = 1 + old.in_channels // block
    if shared.in_channels != 3 or channels != frames * 3 + 1 or old.bias is not None:
        raise ValueError("Unsupported temporal encoder")
    encode = nn.Conv2d(channels, frames * block, shared.kernel_size, stride=shared.stride,
                       padding=shared.padding)
    encode.weight.zero_()
    for i in range(frames):
        dst = slice(i * block, (i + 1) * block)
        encode.weight[dst, 3*i:3*i+3].copy_(shared.weight)
        encode.bias[dst].copy_(shared.bias)
    fused = nn.Conv2d(frames * block, old.out_channels, old.kernel_size, stride=old.stride,
                      padding=old.padding, bias=False)
    fused.weight.zero_()
    fused.weight[:, block:].add_(old.weight)
    fused.weight[:, :-block].sub_(old.weight)
    mix[0] = fused
    return nn.Sequential(encode, nn.ReLU(), mix).eval()


@torch.no_grad()
def optimize(net):
    """Return an independent eval network. The source model and weights are untouched."""
    out = copy.deepcopy(net).eval()
    if out.motion_stem is not None or out._split_residual:
        raise ValueError("Separate motion stems and split residuals require the original ONNX exporter")
    if out._residual_input:
        out._residual_input = False
        out.conv1.weight[:, -1].div_(MOTION_SCALE)
    if out.temporal_stem is not None:
        out.temporal_stem = temporal_4d(out.temporal_stem, out.conv1.in_channels)
    return out


def pack(x, net):
    """Normalized NCHW RGB to static network input, before INT8 scale and zero point."""
    if not net._residual_input:
        return x
    frames = x.reshape(len(x), net._frames_in, 3, *x.shape[2:])
    luma = x.new_tensor([.299, .587, .114]).view(1, 1, 3, 1, 1)
    diff = (frames[:, 1:] - frames[:, :-1]).abs() * net._res_std
    extra = (diff * luma).sum(2).mean(1, keepdim=True)
    return torch.cat((x, extra * MOTION_SCALE), dim=1)
