"""Export both heads and compare the packaged ONNX graph against the checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from common import CLASSES, CURRENT, make_aux, sha


class Heads(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, clips):
        y = self.model(clips)
        return y[:, :6], y[:, 6:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CURRENT / "side2_tsm4.pt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = Heads(make_aux(args.checkpoint)).eval()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    args.out.mkdir(parents=True, exist_ok=False)
    dest = args.out / "slowfast_action6_side.onnx"
    torch.manual_seed(2)
    x = torch.randn(1, 8, 3, 224, 224)
    torch.onnx.export(
        model,
        x,
        str(dest),
        input_names=["clips"],
        output_names=["action_logits", "side_logits"],
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(dest)
    metadata = dict(
        model_type="SlowFast-R50",
        slow_indices="[2,4]",
        keyframe_index="3",
        output_activation="none",
        classes=json.dumps(CLASSES),
        side_classes='["FH","BH"]',
        sampling="contiguous",
        checkpoint_sha256=sha(args.checkpoint),
        checkpoint_epoch=str(ck["epoch"]),
        tcn_volley_threshold="0.84",
        preprocessing=json.dumps(
            dict(
                ball_crop=True,
                ball_crop_margin=64,
                resize=[224, 224],
                resize_mode="PIL.ImageOps.pad",
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                color="RGB",
            )
        ),
        classifier="action6_side2",
        pooling="slowfast",
        fast_frames="8",
        serve_head="false",
        tsm_source_weight=str(ck["config"]["tsm_weight"]),
        side_loss_weight=str(ck["config"]["side_loss_weight"]),
        action_decoder="tcn_volley_side2_else_action6",
    )
    onnx.helper.set_model_props(graph, metadata)
    onnx.save_model(
        graph,
        dest,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=dest.with_suffix(".data").name,
        size_threshold=4000000,
    )
    onnx.checker.check_model(str(dest))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(dest), options, providers=["CPUExecutionProvider"]
    )
    with torch.inference_mode():
        for a, b in zip(model(x), session.run(None, {"clips": x.numpy()}), strict=True):
            np.testing.assert_allclose(a.numpy(), b, atol=1e-4, rtol=1e-4)
    print(dest, sha(dest))
    print(dest.with_suffix(".data"), sha(dest.with_suffix(".data")))


if __name__ == "__main__":
    main()
