"""Read-only inputs and run products. Override the roots if the data is mounted elsewhere."""

import os
from pathlib import Path

ROOT = Path(
    os.environ.get(
        "COURT_ROOT",
        "/mnt/data_7t/chenpeng/project/tools/tennis_ball/court_keypoints",
    )
).expanduser().resolve()
DATA = ROOT / "data"
MODELS = ROOT / "models"
EXPERIMENTS = ROOT / "experiments"
TENNIS_BALL = Path(
    os.environ.get(
        "TENNIS_BALL_ROOT",
        "/mnt/data_7t/chenpeng/project/tools/Tennis-Ball",
    )
).expanduser().resolve()
TENNIS_BALL_DATA = Path(
    os.environ.get(
        "TENNIS_BALL_DATA_ROOT",
        "/mnt/data_7t/chenpeng/project/tools/Tennis-Ball_data",
    )
).expanduser().resolve()
ULTRALYTICS = Path(
    os.environ.get(
        "ULTRALYTICS_ROOT",
        "/mnt/data_7t/chenpeng/project/tools/ultralytics-main",
    )
).expanduser().resolve()
AUX = Path(
    os.environ.get(
        "COURT_AUX_ROOT",
        "/mnt/data_7t/xiaoshu/dataset/ball_data/tennis/train/racketvision",
    )
).expanduser()
