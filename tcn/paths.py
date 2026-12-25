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
Y = E / "20261223_luna_joint_review"
U = Y / "review044"
FEATURES = Y / "review046"
C3 = U / "joint3/A_G.onnx"
S = E / "20261223_scratch"
B = E / "20261223_ballistic"
M = E / "20261223_kinetic"
J = E / "20261222_joint3d"
F = E / "20261223_161558_reviewed_KEtr"
CURRENT = ROOT / "current/models/A_G.onnx"
