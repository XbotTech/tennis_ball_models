"""Train court keypoints at a fixed rectangular input on one GPU or with torchrun."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from paths import ULTRALYTICS

sys.path.insert(0, str(ULTRALYTICS))

from ultralytics.data.augment import LetterBox, RandomPerspective
from ultralytics.models.yolo.pose.train import PoseTrainer
from ultralytics.utils import LOGGER, RANK, YAML

INPUT_SHAPE = (640, 1024)  # height, width


class CourtRectTrainer(PoseTrainer):
    """Keep every batch at the same rectangular size, including distributed validation."""

    def __init__(self, input_shape=INPUT_SHAPE, **kwargs):
        """Accept an explicit stride-aligned (height, width) for single-GPU experiments."""
        self.input_shape = tuple(input_shape)
        if len(self.input_shape) != 2 or any(x <= 0 or x % 32 for x in self.input_shape):
            raise ValueError("Input height and width must be positive multiples of 32")
        super().__init__(**kwargs)

    def build_dataset(self, img_path, mode="train", batch=None):
        """Reuse pose transforms with fixed batch shapes and aspect-preserving padding."""
        dataset = super().build_dataset(img_path, mode, batch)
        dataset.batch_shapes[:] = self.input_shape
        if mode == "train":
            # LetterBox consumes rect_shape, so the subsequent affine needs its own output size.
            for transform in dataset.transforms[0].transforms:
                if isinstance(transform, RandomPerspective):
                    transform.size = self.input_shape[::-1]
            dataset.transforms.insert(0, LetterBox(new_shape=self.input_shape))
        LOGGER.info(f"rank={RANK} {mode}: fixed input (height, width)={self.input_shape}, images={len(dataset)}")
        return dataset

    def preprocess_batch(self, batch):
        """Check actual training tensors before sending them to the model."""
        if tuple(batch["img"].shape[-2:]) != self.input_shape:
            raise ValueError(f"Unexpected training input shape: {tuple(batch['img'].shape)}")
        return super().preprocess_batch(batch)


def main():
    """Select a configuration and shape while retaining the rectangular data pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=ROOT / "train_rect.yaml")
    parser.add_argument("--imgsz", type=int, nargs=2, default=INPUT_SHAPE, metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args()
    config = YAML.load(args.cfg)
    if "," in str(config["device"]) and int(os.environ.get("WORLD_SIZE", "1")) == 1:
        raise SystemExit(
            "Use: CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 train_rect.py"
        )
    if not config["rect"] or any(config[key] for key in ("mosaic", "mixup", "cutmix", "close_mosaic", "multi_scale")):
        raise ValueError("Fixed-size training requires rect=true and mosaic/mixup/cutmix/close_mosaic/multi_scale=0")
    config["imgsz"] = max(args.imgsz)
    trainer = CourtRectTrainer(input_shape=args.imgsz, overrides=config)
    if RANK in {-1, 0}:
        YAML.save(
            trainer.save_dir / "input_shape.yaml",
            {"height": args.imgsz[0], "width": args.imgsz[1], "resize": "letterbox"},
        )
    trainer.train()


if __name__ == "__main__":
    main()
