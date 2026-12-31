"""WASB 统一球检测数据集：扫描多个数据源，产出「3 帧输入 + 3 张热图目标」。

数据源可以是 gridtracknet（match*/）、tracknetv1（game*/Clip*/）、
racketvision（matchN_rally/）任意的目录，只要每个「clip 目录」下有
``frames/``（含 png/jpg）和一个 label CSV（``Labels.csv`` 或 ``Label.csv``），
label 列为 ``file name, visibility, x-coordinate, y-coordinate, status``。

产出：x = (3*(seq_len+2*input_context), H, W) 输入，y = (seq_len, H, W) 热图（每帧一张，
可见球处高斯峰，不可见全零）。
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ball_detect.datasets.tracknet import binary_heatmap, gaussian_heatmap, input_indices
from ball_detect.datasets.label_geometry import label_mapper
from ball_detect.letterbox import apply_letterbox, build_letterbox_transform


def _frame_idx(filename: str) -> int:
    digits = "".join(ch for ch in Path(filename).stem if ch.isdigit())
    return int(digits) if digits else -1


def _find_label(clip: Path):
    for name in ("Labels.csv", "Label.csv"):
        p = clip / name
        if p.exists():
            return p
    return None


def find_clips(roots: Sequence[str]) -> List[Path]:
    """扫描数据源根目录，返回所有 clip 目录（含 frames/ + label CSV）。

    root 本身就是一个 clip 目录时也接受 —— 这样列 sources 时可以精确到单个 clip，
    避免把同父目录下的脏数据（如 OOD 标签）一起吸进来。
    """
    clips = []
    for root in roots:
        root = Path(root)
        # rglob("*") 不含自身，所以要把 root 单独带上
        for d in [root, *sorted(root.rglob("*"))]:
            if (d / "frames").is_dir() and _find_label(d) is not None:
                clips.append(d)
    return clips


def window_displacements(labels, indices, start):
    """Max displacement to a real, labelled neighbor within this consecutive window.

    Coordinates already use input pixels. A common horizontal flip preserves length.
    Repeated context and absent balls contribute no displacement.
    """
    out = [-1.] * len(indices)
    for t, (a, b) in enumerate(zip(indices, indices[1:])):
        if a != start + t or b != a + 1:
            continue
        va, x1, y1 = labels[a]
        vb, x2, y2 = labels[b]
        if va >= 1 and vb >= 1:
            d = math.hypot(x1 - x2, y1 - y2)
            out[t] = max(out[t], d)
            out[t + 1] = max(out[t + 1], d)
    return torch.tensor(out, dtype=torch.float32)


class WasbDataset(Dataset):
    def __init__(self, clips: Sequence[Path], seq_len: int = 3, height: int = 288,
                 width: int = 512, sigma: float = 2.5, frame_stride: int = 1,
                 input_mode: str = "rgb", color_jitter: dict = None,
                 horizontal_flip_p: float = 0.5, normalize: dict = None,
                 halfpixel: bool = False, occlusion: dict = None,
                 degradation: dict = None, pair_windows: bool = False,
                 skip_unusable: bool = False, target_type: str = "heatmap",
                 target_radius: float | None = None, require_consecutive: bool = False,
                 fast_input: bool = False, input_context: int = 0,
                 supervise_context: bool = False, target_context: int | None = None,
                 return_displacements: bool = False):
        if input_context not in (0, 1, 2) or (input_context and pair_windows):
            raise ValueError("input_context supports up to two neighbors per side without pair_windows")
        self.input_context = input_context
        self.target_context = input_context if target_context is None else target_context
        if supervise_context and (not 1 <= self.target_context <= input_context
                                  or seq_len != 3 or not skip_unusable):
            raise ValueError("Context supervision requires three valid targets and symmetric neighbors")
        if return_displacements and not (supervise_context and require_consecutive):
            raise ValueError("Displacement supervision requires real consecutive targets")
        self.return_displacements = return_displacements
        self.supervise_context = supervise_context
        self.fast_input = bool(fast_input)
        self.gapped_windows = 0
        self.halfpixel = bool(halfpixel)
        # 帧级可用性：Labels.csv 的可选列 usable（1/0，缺省 1）。
        # True 时，窗口内任一帧 usable=0 的 center 样本直接跳过（训练集用）。
        self.skip_unusable = bool(skip_unusable)
        # 遮挡/丢帧训练：按概率把**中间帧**置零/加噪（只影响训练样本，不动标签）。
        self.occlusion = occlusion or {}
        # 轻度退化：与 occlusion 不同，只做模糊/JPEG/轻微运动模糊/噪声，
        # 不贴块、不替换帧、不遮挡球；默认对同一窗口的三帧用同一组参数。
        self.degradation = degradation or {}
        # 相邻窗口一致性：样本额外返回前一窗口 [t-2,t-1,t]（共 4 帧）。
        self.pair_windows = bool(pair_windows)
        self.seq_len = seq_len
        self.height = height
        self.width = width
        self.sigma = sigma
        # 标签形状：heatmap = 高斯软标签（sigma），binary = 二值圆盘硬标签（target_radius）。
        # binary 模式下 sigma 不参与目标生成。
        self.target_type = target_type
        self.target_radius = float(target_radius if target_radius is not None else sigma)
        self.seq_len = int(seq_len)
        self.radius = seq_len // 2
        # Supervised window. Extra input context does not affect sample IDs.
        # 3 帧: center-1..center+1；12 帧: center-6..center+5（center 在索引 6）
        self.start = -self.radius
        self.frame_stride = frame_stride
        self.input_mode = input_mode  # "rgb" 或 "bgr"
        self.color_jitter = color_jitter or {}  # {p, brightness, contrast, saturation}
        self.horizontal_flip_p = horizontal_flip_p
        self.normalize = normalize or {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
        self._clips: List[dict] = []
        self._samples: List[tuple] = []

        for clip in clips:
            data = self._load_clip(Path(clip))
            if data is None:
                continue
            clip_idx = len(self._clips)
            self._clips.append(data)
            n = len(data["frames"])
            usable = data.get("usable")
            extra = 1 if self.pair_windows else 0
            ids = [_frame_idx(f) for f in data["frames"]] if require_consecutive else None
            for center in range(-self.start, n - self.start - self.seq_len + 1,
                                frame_stride):
                if self.skip_unusable and usable is not None:
                    # 与 __getitem__ 的窗口完全一致（越界按 clamp 处理）：
                    # pair_windows 时还要看 t-2 那一帧
                    win = [min(max(j, 0), n - 1)
                           for j in range(center + self.start - extra,
                                          center + self.start + self.seq_len)]
                    if any(not usable[j] for j in win):
                        continue
                if ids is not None:
                    first = max(0, center + self.start - extra)
                    last = center + self.start + self.seq_len
                    if any(ids[j] != ids[j - 1] + 1 for j in range(first + 1, last)):
                        self.gapped_windows += 1
                        continue
                self._samples.append((clip_idx, center))

    def _load_clip(self, clip: Path):
        label_path = _find_label(clip)
        frames_dir = clip / "frames"
        if label_path is None or not frames_dir.is_dir():
            return None
        exts = (".png", ".jpg", ".jpeg")
        frames = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in exts)
        if len(frames) < self.seq_len:
            return None

        probe = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
        if probe is None:
            return None
        orig_h, orig_w = probe.shape[:2]
        # letterbox：单一等比 scale + 居中填充。原图宽高比已等于目标时 padding 为 0，
        # 与旧的按轴拉伸逐像素等价（见 ball_detect/letterbox.py 顶部说明）。
        lb = build_letterbox_transform(orig_w, orig_h, self.width, self.height,
                                       halfpixel=self.halfpixel)
        map_label = label_mapper(clip, lb)

        labels = {}
        usable = {}
        with open(label_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                idx = _frame_idx(row["file name"])
                if idx < 0:
                    continue
                vis = int(row["visibility"])
                x = row["x-coordinate"].strip()
                y = row["y-coordinate"].strip()
                if vis >= 1 and x and y:
                    cx, cy = map_label(float(x), float(y))
                else:
                    vis, cx, cy = 0, 0.0, 0.0
                labels[idx] = (vis, cx, cy)
                u = (row.get("usable") or "1").strip().lower()
                usable[idx] = u not in ("0", "false", "no")

        aligned = []
        usable_aligned = []
        for p in frames:
            idx = _frame_idx(p.name)
            if idx in labels:
                vis, cx, cy = labels[idx]
                aligned.append((str(p), vis, cx, cy))
                usable_aligned.append(usable.get(idx, True))
        if len(aligned) < self.seq_len:
            return None
        return {
            "frames": [a[0] for a in aligned],
            "labels": [(a[1], a[2], a[3]) for a in aligned],
            "usable": usable_aligned,
            "lb": lb,
        }

    def _color_jitter(self, frames):
        """跨帧一致的颜色抖动（亮度/对比度/饱和度/色相，幅度由配置指定）。"""
        p = self.color_jitter.get("p", 0.0)
        if p <= 0 or random.random() >= p:
            return frames
        mag = lambda k, d: self.color_jitter.get(k, d)
        b = 1.0 + random.uniform(-mag("brightness", 0.1), mag("brightness", 0.1))
        c = 1.0 + random.uniform(-mag("contrast", 0.1), mag("contrast", 0.1))
        s = 1.0 + random.uniform(-mag("saturation", 0.1), mag("saturation", 0.1))
        h = random.uniform(-mag("hue", 0.0), mag("hue", 0.0))
        out = []
        for img in frames:
            img = img * b
            img = (img - 0.5) * c + 0.5
            if self.fast_input:
                planes = np.ascontiguousarray(img.transpose(2, 0, 1))
                mean = (planes[0] + planes[1] + planes[2]) / 3.0
                planes -= mean
                planes *= s
                planes += mean
                img = planes.transpose(1, 2, 0)
            else:
                mean = img.mean(axis=2, keepdims=True)
                img = (img - mean) * s + mean
            if h != 0.0:
                img = self._shift_hue(img, h)
            out.append(np.clip(img, 0.0, 1.0))
        return out

    @staticmethod
    def _shift_hue(img, hue_factor):
        """RGB(0-1) 做色相旋转（hue_factor 与 torchvision 一致：0.5 = 180°）。"""
        u8 = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)
        hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(np.int32) + int(round(hue_factor * 180))) % 180
        hsv[..., 0] = hsv[..., 0].astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

    def _normalize(self, frames):
        """归一化：normalized = (img - mean) / std（img 已 /255 到 [0,1]）。"""
        mean = np.array(self.normalize.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        std = np.array(self.normalize.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
        return [(f - mean) / std for f in frames]

    def _pack_chw(self, frames):
        # Keep the same FP32 subtraction and division, changing only the layout.
        packed = np.empty((len(frames), 3, self.height, self.width), dtype=np.float32)
        for k, frame in enumerate(frames):
            packed[k] = frame.transpose(2, 0, 1)
        mean = np.asarray(self.normalize.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        std = np.asarray(self.normalize.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
        packed -= mean.reshape(1, -1, 1, 1)
        packed /= std.reshape(1, -1, 1, 1)
        return torch.from_numpy(packed).flatten(0, 1)

    def __len__(self) -> int:
        return len(self._samples)

    def _degrade_frames(self, frames: list) -> list:
        """轻度退化：整个 3 帧窗口用同一组退化参数（更接近真实视频）。

        只包含 blur / jpeg / motion_blur / noise 四种轻量模式；
        参数由 config 控制，默认值刻意比 occlusion 温和得多。
        """
        mode = str(self.degradation.get("mode", "mix"))
        if mode == "mix":
            mode = random.choices(
                ["blur", "jpeg", "motion_blur", "noise"],
                weights=[0.40, 0.40, 0.15, 0.05])[0]

        if mode == "blur":
            k = random.choice(self.degradation.get("blur_ksizes", [3, 5]))
            return [cv2.GaussianBlur(f, (k, k), 0) for f in frames]

        if mode == "jpeg":
            q_lo, q_hi = self.degradation.get("jpeg_quality", [55, 90])
            q = random.randint(int(q_lo), int(q_hi))
            out = []
            for f in frames:
                u8 = (np.clip(f, 0, 1) * 255).astype(np.uint8)
                ok, enc = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, q])
                if not ok:
                    out.append(f)
                    continue
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                out.append(dec.astype(np.float32) / 255.0)
            return out

        if mode == "motion_blur":
            length = random.choice(self.degradation.get("motion_lengths", [3, 5]))
            angle = random.uniform(0, 180)
            kernel = np.zeros((length, length), np.float32)
            cv2.line(kernel, (0, length // 2), (length - 1, length // 2), 1.0, 1)
            m = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5),
                                        angle, 1.0)
            kernel = cv2.warpAffine(kernel, m, (length, length))
            s = kernel.sum()
            if s > 0:
                kernel /= s
            return [cv2.filter2D(f, -1, kernel) for f in frames]

        if mode == "noise":
            lo, hi = self.degradation.get("noise_std", [0.005, 0.03])
            std = random.uniform(float(lo), float(hi))
            return [np.clip(f + np.random.normal(0.0, std, f.shape), 0, 1)
                    .astype(np.float32) for f in frames]

        return frames

    def _occlude(self, frame: np.ndarray, frames: list, ci: int,
                 ball_xy=None) -> np.ndarray:
        """对单帧做**真实退化**模拟（输入是 RGB [0,1]，未归一化）。

        部署时模型看到的是真实图像，只是球难看清；所以默认不用 zero。
        """
        mode = str(self.occlusion.get("mode", "mix"))
        if mode == "mix":
            mode = random.choices(
                ["blur", "motion_blur", "jpeg", "occluder", "replace"],
                weights=[0.35, 0.20, 0.15, 0.20, 0.10])[0]

        if mode == "blur":
            k = random.choice([7, 9, 13, 15])
            return cv2.GaussianBlur(frame, (k, k), 0)

        if mode == "motion_blur":
            length = random.choice([9, 13, 17, 21])
            angle = random.uniform(0, 180)
            kernel = np.zeros((length, length), np.float32)
            cv2.line(kernel, (0, length // 2), (length - 1, length // 2), 1.0, 1)
            m = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
            kernel = cv2.warpAffine(kernel, m, (length, length))
            s = kernel.sum()
            if s > 0:
                kernel /= s
            return cv2.filter2D(frame, -1, kernel)

        if mode == "jpeg":
            u8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
            q = random.randint(15, 40)
            ok, enc = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, q])
            if not ok:
                return frame
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            return (dec.astype(np.float32) / 255.0)  # 输入本来就是 RGB，imdecode 保持

        if mode == "occluder":
            h, w, _ = frame.shape
            out = frame.copy()
            ph = random.randint(max(16, h // 8), max(24, h // 3))
            pw = random.randint(max(16, w // 8), max(24, w // 3))
            if ball_xy is not None:
                bx, by = int(ball_xy[0]), int(ball_xy[1])
            else:
                bx, by = random.randint(pw, w - pw), random.randint(ph, h - ph)
            y0 = int(np.clip(by - ph // 2, 0, h - ph))
            x0 = int(np.clip(bx - pw // 2, 0, w - pw))
            # 从同帧其他位置取纹理块（球拍/人/背景的一部分）
            sy = random.randint(0, max(0, h - ph))
            sx = random.randint(0, max(0, w - pw))
            src = frame[sy:sy + ph, sx:sx + pw]
            if src.shape[:2] != (ph, pw):
                src = cv2.resize(src, (pw, ph))
            out[y0:y0 + ph, x0:x0 + pw] = src
            return out

        if mode == "replace":
            # 用前一帧替换（clip 开头用后一帧）
            j = ci - 1 if ci > 0 else ci + 1
            if 0 <= j < len(frames):
                return frames[j].copy()
            return frame

        # 兼容旧模式（zero 不推荐：部署里不会出现全零/均值色帧）
        if mode == "noise":
            return np.clip(frame + np.random.normal(0.0, 0.15, frame.shape), 0, 1).astype(np.float32)
        if mode == "patch":
            h, w, _ = frame.shape
            ph, pw = max(8, h // 4), max(8, w // 4)
            y0, x0 = random.randint(0, h - ph), random.randint(0, w - pw)
            out = frame.copy()
            out[y0:y0 + ph, x0:x0 + pw] = 0.0
            return out
        return np.zeros_like(frame)

    def __getitem__(self, i: int):
        clip_idx, center = self._samples[i]
        clip = self._clips[clip_idx]

        extra = 1 if self.pair_windows else 0
        if self.pair_windows and self.seq_len != 3:
            raise ValueError("pair_windows 只支持 seq_len=3")
        n_frames = len(clip["frames"])
        # 输入窗口 [center+start, center+start+seq_len)；pair_windows 多取 t-2
        idxs = [min(max(j, 0), n_frames - 1)
                for j in range(center + self.start - extra,
                               center + self.start + self.seq_len)]
        if self.input_context:
            idxs = input_indices(clip, center + self.start, self.seq_len, self.input_context)
        frames = []
        for j in idxs:
            img = cv2.imread(clip["frames"][j], cv2.IMREAD_COLOR)
            if self.input_mode == "rgb":
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = apply_letterbox(img, clip["lb"])
            frames.append(img.astype(np.float32) / 255.0)
        frames = self._color_jitter(frames)
        flip = self.horizontal_flip_p > 0 and random.random() < self.horizontal_flip_p
        if flip:
            if self.fast_input:
                frames = [cv2.flip(f, 1) for f in frames]
            else:
                frames = [np.ascontiguousarray(f[:, ::-1, :]) for f in frames]

        # 轻度退化：整个窗口一起处理，在归一化之前作用在真实 RGB [0,1] 上。
        deg_p = float(self.degradation.get("p", 0.0))
        if deg_p > 0 and random.random() < deg_p:
            frames = self._degrade_frames(frames)

        # 遮挡/退化：只作用于中间帧（t），两个窗口共用同一帧，保持一致。
        # 在归一化之前作用在真实 RGB [0,1] 帧上（模糊/压缩/贴块才有真实语义）。
        occ_p = float(self.occlusion.get("p", 0.0))
        if occ_p > 0 and random.random() < occ_p:
            ci = self.radius + extra + self.input_context
            vis, cx, cy = clip["labels"][center]
            ball_xy = (cx, cy) if vis >= 1 else None
            frames[ci] = self._occlude(frames[ci], frames, ci, ball_xy)

        def _to_x(fs):
            x = np.concatenate(fs, axis=2)
            return torch.from_numpy(x).permute(2, 0, 1)  # (3*seq_len, H, W)

        if self.fast_input and not self.pair_windows:
            x = self._pack_chw(frames)
        else:
            frames = self._normalize(frames)
        if self.pair_windows:
            x_cur = _to_x(frames[extra:extra + 3])
            x_prev = _to_x(frames[0:3])
        elif not self.fast_input:
            x = _to_x(frames)

        if getattr(self, "residual_cache", None):
            from .wasb_residual import attach
            x = attach(x, clip, idxs, self.residual_cache, flip)
        hms = []
        start = center + self.start
        targets = range(start, start + self.seq_len)
        if self.supervise_context:
            # S consumes seven inputs but supervises the middle five only.
            first = self.input_context - self.target_context
            targets = idxs[first:first + self.seq_len + 2 * self.target_context]
        for slot, j in enumerate(targets):
            # Padded edge images are inputs only. A genuine no-ball label stays zero.
            if self.supervise_context and j != start - self.target_context + slot:
                hms.append(np.full((self.height, self.width), -1., dtype=np.float32))
                continue
            vis, cx, cy = clip["labels"][j]
            if vis >= 1:
                if flip:
                    # letterbox 是居中填充，镜像后 (翻转后的图, 翻转后的标签) 仍是
                    # 自洽的一对，所以 W-1-cx 依旧成立。仅当 (target - resized) 为
                    # 奇数时左右填充差 1px，镜像图不是「规范 letterbox 输出」，
                    # 但样本本身合法 —— ≤1px 的观感差异，非正确性问题。
                    cx = self.width - 1 - cx
                if self.target_type == "binary":
                    hms.append(binary_heatmap(self.height, self.width, cx, cy,
                                              self.target_radius))
                else:
                    hms.append(gaussian_heatmap(self.height, self.width, cx, cy, self.sigma))
            else:
                hms.append(np.zeros((self.height, self.width), dtype=np.float32))
        y = torch.from_numpy(np.stack(hms, axis=0))  # (seq_len, H, W)
        if self.return_displacements:
            return x, (y, window_displacements(clip["labels"], targets, start - self.target_context))
        if self.pair_windows:
            return x_cur, x_prev, y
        return x, y

    def get_eval_sample(self, i: int, *, cache=None):
        """返回 (x, vis, (cx, cy))，供评估 P/R 用（不做颜色抖动/翻转）。"""
        clip_idx, center = self._samples[i]
        clip = self._clips[clip_idx]
        frames = []
        for j in input_indices(clip, center + self.start, self.seq_len, self.input_context):
            key = (clip_idx, j)
            if cache is not None and key in cache:
                frames.append(cache[key])
                continue
            img = cv2.imread(clip["frames"][j], cv2.IMREAD_COLOR)
            if self.input_mode == "rgb":
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = apply_letterbox(img, clip["lb"])
            frames.append(img.astype(np.float32) / 255.0)
            if cache is not None:
                cache[key] = frames[-1]
        frames = self._normalize(frames)
        x = np.concatenate(frames, axis=2)
        x = torch.from_numpy(x).permute(2, 0, 1)  # (3*seq_len, H, W)
        vis, cx, cy = clip["labels"][center]
        return x, vis, (cx, cy)


__all__ = ["WasbDataset", "find_clips"]
