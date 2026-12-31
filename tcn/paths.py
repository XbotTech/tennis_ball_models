"""Read-only inputs. Override the root if the data is mounted elsewhere."""

import os
from pathlib import Path

ROOT = (
    Path(
        os.environ.get(
            "TCN_ROOT",
            "/mnt/data_7t/chenpeng/project/tools/tennis_ball/action_recog_tcn",
        )
    )
    .expanduser()
    .resolve()
)
E = ROOT / "experiments"
LUNA = E / "20261223_luna_joint_review"
U = LUNA / "review044"
FEATURES = LUNA / "review046"
C3 = U / "joint3/A_G.onnx"
S = E / "20261223_scratch"
B = E / "20261223_ballistic"
M = E / "20261223_kinetic"
J = E / "20261222_joint3d"
REVIEW = E / "20261230_confirm76_8CGe"
REFIT = E / "20261230_214914_fulljoint_lWit"
RELEASE = E / "20261230_223127_isolate_UI4A"
F = Y = REVIEW / "rect"
CURRENT = RELEASE / "candidate/A_G.onnx"

# Keep the frozen six-score training baseline (CURRENT) independent of CLI inference.
INFERENCE_MODEL = Path(
    os.environ.get(
        "TCN_EVENT_MODEL",
        Path(__file__).resolve().parent
        / "runs/20261231_net_finetune/p0/model_1232/joint4_net3.onnx",
    )
).expanduser()
