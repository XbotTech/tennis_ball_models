"""Frozen Joint3, used to extract correction training features."""

import hashlib

import numpy as np
import onnxruntime as ort
from paths import C3


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def session(path, gpu):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    providers = ["CPUExecutionProvider"]
    if gpu:
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {"use_tf32": 0, "arena_extend_strategy": "kSameAsRequested"},
            ),
        )
    net = ort.InferenceSession(str(path), options, providers=providers)
    if gpu and net.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA unavailable in ONNX Runtime")
    return net


def infer(net, x):
    return np.concatenate(
        [
            np.concatenate(
                net.run(None, {"tracks": np.ascontiguousarray(x[i : i + 96])}), axis=2
            )
            for i in range(0, len(x), 96)
        ]
    )


def frozen():
    if sha(C3) != "9ac08abe9f4541bbefb6eb75876a78c3ed9102ee4f6d341e5348e0b509c66efb":
        raise ValueError("Unexpected Joint3 checkpoint")
    return session(C3, True)
