"""NumPy reference for an exported WASB PTQ bundle. Frames must be RGB after resizing."""
import numpy as np


def prepare(frames, manifest, *, scale=None, zero_point=None):
    """Return float NCHW for ONNX, or native signed INT8 NHWC when RKNN input parameters are supplied."""
    n = manifest["frames_in"]
    _, channels, height, width = manifest["input_nchw"]
    if frames.dtype != np.uint8 or frames.shape != (n, height, width, 3):
        raise ValueError(f"Expected {n} RGB uint8 frames of size {width}x{height}, oldest first")
    norm = manifest["normalization"]
    raw = frames.astype(np.float32)
    rgb = (raw / 255. - np.float32(norm["mean"])) / np.float32(norm["std"])
    x = rgb.transpose(1, 2, 0, 3).reshape(height, width, 3*n)
    factor = manifest["motion_scale"]
    if factor is not None:
        diff = np.abs(np.diff(raw, axis=0))
        motion = (diff * np.float32([.299, .587, .114])).sum(-1).mean(0) * (factor / 255.)
        x = np.concatenate((x, motion[..., None]), axis=2)
    if channels != x.shape[2]:
        raise ValueError("Manifest channel count mismatch")
    if scale is None and zero_point is None:
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    if scale is None or zero_point is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Pass both input scale and zero_point from RKNN_QUERY_INPUT_ATTR")
    q = x / np.float32(scale)
    rounded = np.copysign(np.floor(np.abs(q) + .5), q)
    return np.ascontiguousarray(np.clip(rounded + zero_point, -128, 127).astype(np.int8)[None])
