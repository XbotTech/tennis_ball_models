"""TrackNet 式网球点标注数据集。

数据协议：连续 ``seq_len`` 帧拼接成输入 ``(3*seq_len, H, W)``，目标为
中间帧球心的高斯热图 ``(1, H, W)``（值域 [0,1]，峰值 1 在球心）。
球不可见（visibility=0）时目标为全零热图。

目录结构（TrackNet 官方网球集）::

    root/game*/Clip*/Label.csv + 0000.jpg .. NNNN.jpg

``Label.csv`` 列：``file name, visibility, x-coordinate, y-coordinate, status``。
``visibility``: 0=不可见（x/y 为空），1=可见，2/3=遮挡/击球等（仍有坐标）。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ball_detect.datasets.label_geometry import label_mapper
from ball_detect.letterbox import apply_letterbox, build_letterbox_transform


def gaussian_heatmap(height: int, width: int, cx: float, cy: float,
                     sigma: float) -> np.ndarray:
    """生成峰值 1、位于 (cx, cy) 的二维高斯热图 (H, W)。"""
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    gx = np.exp(-((xs - cx) ** 2) / (2.0 * sigma * sigma))
    gy = np.exp(-((ys - cy) ** 2) / (2.0 * sigma * sigma))
    hm = gy[:, None] * gx[None, :]
    peak = float(hm.max())
    if peak > 0.0:
        hm = hm / peak
    return hm.astype(np.float32)


def binary_heatmap(height: int, width: int, cx: float, cy: float,
                   radius: float) -> np.ndarray:
    """生成峰值 1 的二值圆盘靶子（TrackNetV3 / WASB 的 hard label）。

    与 :func:`gaussian_heatmap` 的区别：圆盘内全为 1、圆盘外全为 0，
    没有高斯衰减。半径是像素单位，需随分辨率等比缩放。
    """
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    d2 = (xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2
    return (d2 <= float(radius) ** 2).astype(np.float32)


def gaussian_1d(length: int, mu: float, sigma: float) -> np.ndarray:
    """生成峰值 1、位于 mu 的一维高斯分布 (length,)。"""
    idx = np.arange(length, dtype=np.float32)
    g = np.exp(-((idx - mu) ** 2) / (2.0 * sigma * sigma))
    return g.astype(np.float32)


def _parse_frame_idx(filename: str) -> int:
    """从 ``0000.jpg`` 取帧序号。"""
    digits = "".join(ch for ch in Path(filename).stem if ch.isdigit())
    return int(digits) if digits else -1


def input_indices(clip, start, length, context):
    """Keep the original targets. Repeat the nearest edge at gaps or masked neighbors."""
    core = range(start, start + length)
    if not context:
        return core
    frames = clip["frames"]
    usable = clip.get("usable")

    def neighbor(edge, direction):
        index = edge + direction
        if not 0 <= index < len(frames):
            return edge
        if usable is not None and not (usable[index] and usable[edge]):
            return edge
        a, b = _parse_frame_idx(frames[edge]), _parse_frame_idx(frames[index])
        return index if min(a, b) >= 0 and b - a == direction else edge

    indices = list(core)
    for _ in range(context):
        indices = [neighbor(indices[0], -1), *indices, neighbor(indices[-1], 1)]
    return indices


class TrackNetDataset(Dataset):
    """网球热图数据集（连续 L 帧 → 中间帧球心热图）。"""

    def __init__(self, root: str, games: Sequence[int] = (1, 2, 3, 4, 5, 6, 7),
                 seq_len: int = 3, height: int = 288, width: int = 512,
                 sigma: float = 2.5, target_type: str = "heatmap",
                 simcc_split_ratio: float = 2.0, simcc_sigma: float = 6.0,
                 halfpixel: bool = False, input_context: int = 0):
        if input_context not in (0, 1, 2):
            raise ValueError("input_context must be 0, 1 or 2")
        self.input_context = input_context
        self.halfpixel = bool(halfpixel)
        self.root = Path(root)
        self.seq_len = seq_len
        self.height = height
        self.width = width
        self.sigma = sigma
        self.target_type = target_type
        self.simcc_split_ratio = simcc_split_ratio
        self.simcc_sigma = simcc_sigma
        self.x_bins = int(round(width * simcc_split_ratio))
        self.y_bins = int(round(height * simcc_split_ratio))
        self.radius = seq_len // 2
        # 输入窗口 = [center + start, center + start + seq_len)
        # 3 帧: center-1..center+1；12 帧: center-6..center+5
        self.start = -self.radius

        self._clips: List[dict] = []
        self._samples: List[Tuple[int, int]] = []

        wanted = set(int(g) for g in games)
        clip_dirs = sorted(self.root.glob("game*/Clip*"))
        for clip in clip_dirs:
            try:
                game = int(clip.parent.name.removeprefix("game"))
            except ValueError:
                continue
            if game not in wanted:
                continue
            clip_data = self._load_clip(clip)
            if clip_data is None:
                continue
            clip_idx = len(self._clips)
            self._clips.append(clip_data)
            n = len(clip_data["frames"])
            for center in range(-self.start, n - self.start - self.seq_len + 1):
                self._samples.append((clip_idx, center))

    def _load_clip(self, clip: Path):
        # 两种命名都认（TrackNetV1 官方叫 Label.csv，本仓库自产的叫 Labels.csv）。
        # 原来只认 Label.csv —— 指向自产数据时会一帧都读不到、评估集静默变空。
        # 不能复用 wasb.py 的 _find_label：wasb 反过来 import 了本模块的
        # gaussian_heatmap，会循环导入，所以在这里展开。
        label_path = None
        for _name in ("Label.csv", "Labels.csv"):
            if (clip / _name).is_file():
                label_path = clip / _name
                break
        if label_path is None:
            return None

        # 支持多种扩展名 —— 原来只 glob "frames/*.jpg"，导致指向 512x288 数据集
        # （帧是 **.png**，为无损）时一帧都扫不到、评估集为空、P/R/F1/MDE 全 0。
        # 2026-10-16 踩过：v8 跑了 2 个 epoch 才发现指标全是 0。写法与 WasbDataset 对齐。
        _exts = (".jpg", ".jpeg", ".png")
        frames = sorted((p for p in (clip / "frames").iterdir()
                         if p.suffix.lower() in _exts),
                        key=lambda p: _parse_frame_idx(p.name))
        if len(frames) < self.seq_len:
            return None

        # 读原图尺寸算缩放比（帧全部同尺寸，读首帧即可）
        probe = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
        if probe is None:
            return None
        orig_h, orig_w = probe.shape[:2]
        # letterbox：单一等比 scale + 居中填充。原图宽高比已等于目标时 padding 为 0，
        # 与旧的按轴拉伸逐像素等价（见 ball_detect/letterbox.py 顶部说明）。
        lb = build_letterbox_transform(orig_w, orig_h, self.width, self.height,
                                       halfpixel=self.halfpixel)
        map_label = label_mapper(clip, lb)

        # 帧序号 -> 标签 (vis, cx, cy)，cx/cy 已映射到热图坐标
        labels: Dict[int, Tuple[int, float, float]] = {}
        with open(label_path, newline="") as fh:
            for row in csv.DictReader(fh):
                idx = _parse_frame_idx(row["file name"])
                if idx < 0:
                    continue
                vis = int(row["visibility"])
                if vis >= 1 and row["x-coordinate"].strip() and row["y-coordinate"].strip():
                    cx, cy = map_label(float(row["x-coordinate"]),
                                       float(row["y-coordinate"]))
                else:
                    vis, cx, cy = 0, 0.0, 0.0
                labels[idx] = (vis, cx, cy)

        # 只保留帧与标签都齐的连续段：按帧列表顺序对齐
        aligned: List[Tuple[str, int, float, float]] = []
        for p in frames:
            idx = _parse_frame_idx(p.name)
            if idx in labels:
                vis, cx, cy = labels[idx]
                aligned.append((str(p), vis, cx, cy))

        if len(aligned) < self.seq_len:
            return None

        return {
            "frames": [a[0] for a in aligned],
            "labels": [(a[1], a[2], a[3]) for a in aligned],
            "lb": lb,
        }

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, i: int):
        clip_idx, center = self._samples[i]
        clip = self._clips[clip_idx]

        frames = []
        for j in input_indices(clip, center + self.start, self.seq_len, self.input_context):
            img = cv2.imread(clip["frames"][j], cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = apply_letterbox(img, clip["lb"])
            frames.append(img)
        x = np.concatenate(frames, axis=2).astype(np.float32) / 255.0
        x = torch.from_numpy(x).permute(2, 0, 1)  # (3*seq_len, H, W)

        vis, cx, cy = clip["labels"][center]
        if self.target_type == "simcc":
            # SimCC 目标：x/y 各一维高斯（bin 空间，中心 = cx/cy * split_ratio）
            if vis >= 1:
                x_label = gaussian_1d(self.x_bins, cx * self.simcc_split_ratio,
                                      self.simcc_sigma)
                y_label = gaussian_1d(self.y_bins, cy * self.simcc_split_ratio,
                                      self.simcc_sigma)
            else:
                x_label = np.zeros(self.x_bins, dtype=np.float32)
                y_label = np.zeros(self.y_bins, dtype=np.float32)
            y = (torch.from_numpy(x_label).unsqueeze(0),
                 torch.from_numpy(y_label).unsqueeze(0))  # 各 (1, bins)
            return x, y

        if vis >= 1:
            hm = gaussian_heatmap(self.height, self.width, cx, cy, self.sigma)
        else:
            hm = np.zeros((self.height, self.width), dtype=np.float32)
        y = torch.from_numpy(hm).unsqueeze(0)  # (1, H, W)
        return x, y

    def get_eval_sample(self, i: int, *, cache=None):
        """返回评估用的 (输入张量, visibility, 球心 (cx, cy))。

        球心 (cx, cy) 在模型坐标空间（width x height），与解码出的球心同空间。
        visibility 沿用 TrackNet 约定：>=1 视为可见（含 2/3 遮挡/击球）。
        """
        clip_idx, center = self._samples[i]
        clip = self._clips[clip_idx]
        frames = []
        for j in input_indices(clip, center + self.start, self.seq_len, self.input_context):
            key = (clip_idx, j)
            if cache is not None and key in cache:
                frames.append(cache[key])
                continue
            img = cv2.imread(clip["frames"][j], cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = apply_letterbox(img, clip["lb"])
            frames.append(img)
            if cache is not None:
                cache[key] = frames[-1]
        x = np.concatenate(frames, axis=2).astype(np.float32) / 255.0
        x = torch.from_numpy(x).permute(2, 0, 1)  # (3*seq_len, H, W)
        vis, cx, cy = clip["labels"][center]
        return x, vis, (cx, cy)


__all__ = ["TrackNetDataset", "gaussian_heatmap", "gaussian_1d"]
