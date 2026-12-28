"""Map a CSV point to the input grid, including older pre-letterboxed datasets."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Callable

from ball_detect.letterbox import LetterboxTransform, build_letterbox_transform


@lru_cache(maxsize=8)
def _read_index(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def label_mapper(clip: Path, lb: LetterboxTransform) -> Callable:
    """Return a per-clip mapper. No I/O in the per-sample training loop.

    Raw CSVs and pixel-aligned caches only need the online transform. For
    legacy caches undo the original nominal scale first, then project onto
    the actual cached grid. Keep the current CSV's edits, visibility and masks.
    """
    if not lb.halfpixel:
        return lb.raw_to_model

    meta_path = clip / "build_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("label_geometry") == "pixel_center":
            return lb.raw_to_model
        if meta.get("halfpixel"):
            # Old rebuild code could set this flag without changing coordinates.
            raise ValueError(f"{meta_path}: halfpixel=true 未注明实际标签映射，请核实 label_geometry")
        width, height = meta["src_w"], meta["src_h"]
    else:
        # Original CSV datasets outside the pre-resized tennis cache.
        root = next((p for p in clip.parents if p.name == "tennis_640x360"), None)
        if root is None:
            return lb.raw_to_model
        path = root / "legacy_geometry.json"
        key = clip.relative_to(root).as_posix()
        if not path.is_file() or key not in _read_index(path):
            raise ValueError(f"{clip}: 缺少原图尺寸，请补充 build_meta.json 或 {path}")
        width, height = _read_index(path)[key]

    old = build_letterbox_transform(width, height, lb.orig_w, lb.orig_h)
    aligned = build_letterbox_transform(width, height, lb.orig_w, lb.orig_h,
                                        halfpixel=True)
    if meta_path.is_file():
        if (old.pad_x, old.pad_y) != (meta["pad_x"], meta["pad_y"]) or abs(
                old.scale - meta["scale"]) > 1e-7:
            raise ValueError(f"{meta_path}: 缓存图像尺寸与建库参数不一致")

    def map_cached(x: float, y: float):
        raw = old.model_to_raw(x, y)
        return lb.raw_to_model(*aligned.raw_to_model(*raw))

    return map_cached
