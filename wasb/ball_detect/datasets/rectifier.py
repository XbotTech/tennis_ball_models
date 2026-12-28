"""Rectifier 训练数据集：从 WASB 预测 CSV 构建轨迹窗口。

manifest 由 `ball_detect.tools.dump_wasb_predictions` 生成：
    {"clips": [{"clip","source","csv","width","height","frames",
                "events": [{"frame": int, "type": "bounce"|"hit"}, ...]}, ...]}

每个 CSV 列：frame,x,y,vis,gt_x,gt_y,gt_vis,inpaint_mask
- 坐标是原图像素；dataset 按 width/height 归一化到 [0,1]
- inpaint_mask = WASB 预测轨迹的真实空洞 mask（TrackNetV3 口径）

训练 mask（TrackNetV3 口径，`use_real_mask=False`）：
    mask = gt_vis & random_mask        # 只随机挖 GT 可见帧
真实空洞 mask（`inpaint_mask`）只在验证/推理时使用；`use_real_mask=True`
可让训练也把真实空洞一起挖掉（消融用）。

random_mask 由 `mask_mode` 决定：
    scatter     : 逐帧伯努利（TrackNetV3 原版，p=mask_ratio）
    contiguous  : 随机 1~2 段连续空洞，长度 1..mask_max_gap（贴近推理分布）
    mixed       : 以 contiguous_prob 概率抽连续段，否则散点
    event_mixed : 事件感知（mixed 的超集）。训练窗口按 `event_center_prob`
                  的比例围绕落点采样；命中落点且抽中 `bounce_mask_prob` 时，
                  把尖点 ±`bounce_mask_span` 帧整段挖掉，并保证空洞两侧
                  各留至少 `event_context` 帧真实上下文。

事件来源（优先级从高到低）：
    1. manifest 每个 clip 的 `events` 字段
    2. `events_file` sidecar：{"<csv 路径>": [{"frame": .., "type": ..}, ...]}
    3. `auto_events=True`：从 GT 轨迹自动检测落点（y 的局部极大 + prominence）
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

# 跳帧视频（racketvision）逐帧间隔不是等时间，不能作为 rectifier 训练数据。
DEFAULT_EXCLUDE_SOURCES = ("racketvision",)


class RectifierWindowDataset(Dataset):
    def __init__(self, manifest: str | Path, split: str = "train",
                 seq_len: int = 16, stride: int | None = None,
                 mask_ratio: float = 0.3, val_ratio: float = 0.1,
                 seed: int = 0, use_real_mask: bool = True,
                 augment_random_mask: bool = True,
                 mask_mode: str = "scatter", contiguous_prob: float = 0.5,
                 mask_max_gap: int = 10, mask_edge_prob: float = 0.2,
                 mask_max_cover: int = 12,
                 exclude_sources: Sequence[str] = DEFAULT_EXCLUDE_SOURCES,
                 events_file: str | Path | None = None,
                 auto_events: bool = False,
                 event_min_prominence: float = 0.03,
                 event_center_prob: float = 0.0,
                 bounce_mask_prob: float = 0.7,
                 bounce_mask_span: Sequence[int] = (1, 5),
                 event_context: int = 4,
                 event_types: Sequence[str] = ("bounce",),
                 event_jitter: int = 4,
                 gt_input_prob: float = 0.0,
                 gt_input_noise: float = 0.0,
                 extra_mask_prob: float = 0.0):
        self.manifest_path = Path(manifest)
        man = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        base = self.manifest_path.parent
        raw_clips = list(man.get("clips", []))
        if not raw_clips:
            raise RuntimeError(f"manifest 为空: {manifest}")
        if split not in ("train", "val", "all"):
            raise ValueError(f"unknown split: {split}")
        if mask_mode not in ("scatter", "contiguous", "mixed", "event_mixed"):
            raise ValueError(f"unknown mask_mode: {mask_mode}")

        # 先进过滤/去重，再划分，避免被排除的 source 影响 train/val 组成
        exclude = {str(s) for s in (exclude_sources or ())}
        clips, seen_csv = [], set()
        self.n_excluded = 0
        self.n_duplicate = 0
        for rec in raw_clips:
            if rec.get("source") in exclude:
                self.n_excluded += 1
                continue
            key = rec.get("csv")
            if key in seen_csv:
                # 老 manifest 里 tracknetv1 的 CSV 名丢了 game 目录，
                # 多个 clip 指向同一个文件；去重可避免 train/val 泄漏。
                self.n_duplicate += 1
                continue
            seen_csv.add(key)
            clips.append(rec)

        # 按 clip 名稳定划分 train/val，避免同一段视频泄漏到两边
        rng = random.Random(seed)
        order = list(range(len(clips)))
        rng.shuffle(order)
        n_val = max(1, int(round(len(order) * float(val_ratio)))) if val_ratio > 0 else 0
        val_set = set(order[:n_val])
        wanted = val_set if split == "val" else (set(order[n_val:]) if split == "train" else set(order))

        self.seq_len = int(seq_len)
        self.stride = int(stride if stride is not None else (1 if split == "train" else self.seq_len))
        self.mask_ratio = float(mask_ratio)
        self.use_real_mask = bool(use_real_mask)
        self.augment_random_mask = bool(augment_random_mask)
        self.mask_mode = mask_mode
        self.contiguous_prob = float(contiguous_prob)
        self.mask_max_gap = int(mask_max_gap)
        self.mask_edge_prob = float(mask_edge_prob)
        self.mask_max_cover = int(mask_max_cover)
        self.is_train = split == "train"

        # 事件感知参数
        # 1.0 = 只采事件窗口（不混普通窗口）；用于"专门训练落点拟合"
        self.event_center_prob = min(max(float(event_center_prob), 0.0), 1.0)
        self.bounce_mask_prob = min(max(float(bounce_mask_prob), 0.0), 1.0)
        lo, hi = int(bounce_mask_span[0]), int(bounce_mask_span[1])
        if lo < 0 or hi < lo:
            raise ValueError(f"invalid bounce_mask_span: {bounce_mask_span}")
        self.bounce_mask_span = (lo, hi)
        self.event_context = max(0, int(event_context))
        self.event_types = tuple(str(t) for t in event_types)
        self.event_jitter = max(0, int(event_jitter))
        # 输入源混合：以 gt_input_prob 的概率用 GT 轨迹代替 WASB 预测轨迹。
        # 目标始终是 GT；按整个窗口选择，避免同一窗口内混用两种分布。
        self.gt_input_prob = min(max(float(gt_input_prob), 0.0), 1.0)
        self.gt_input_noise = max(0.0, float(gt_input_noise))
        # 尖点 mask 之外再叠加一段随机空洞的概率（避免只练"尖点"这一种分布）
        self.extra_mask_prob = min(max(float(extra_mask_prob), 0.0), 1.0)
        self.auto_events = bool(auto_events)
        self.event_min_prominence = float(event_min_prominence)
        self._event_map = self._load_event_map(events_file)

        self.clips: List[Dict] = []
        self.samples: List[tuple[int, int, int]] = []   # (clip_idx, start, event_local)
        self.n_events = 0
        self.n_event_samples = 0

        base_samples: List[tuple[int, int, int]] = []
        event_candidates: List[tuple[int, int, int]] = []
        for idx in sorted(wanted):
            rec = clips[idx]
            clip = self._load_csv(base / rec["csv"], rec)
            if clip is None:
                continue
            ci = len(self.clips)
            events = self._clip_events(rec, clip)
            clip["events"] = events
            self.clips.append(clip)
            n = clip["n"]
            self.n_events += len(events)
            for s in range(0, n - self.seq_len + 1, self.stride):
                mask = clip["real_mask"][s:s + self.seq_len]
                vis = clip["gt_vis"][s:s + self.seq_len]
                if split == "val" and not np.any((mask > 0) & (vis > 0)):
                    # 验证只保留有真实空洞/飞点可修的窗口
                    continue
                base_samples.append((ci, s, -1))
            if self.is_train and self.event_center_prob > 0:
                event_candidates.extend(self._event_window_samples(ci, clip, events))

        self.samples = base_samples
        if self.is_train and self.event_center_prob > 0 and event_candidates:
            p = self.event_center_prob
            if p >= 1.0:
                # 纯事件窗口：不混入普通窗口
                self.samples = list(event_candidates)
                self.n_event_samples = len(self.samples)
            # 让事件窗口占 event_center_prob（例如 0.5 → 事件窗口与普通窗口 1:1）
            n_event = 0 if p >= 1.0 else int(round(len(base_samples) * p / max(1e-6, 1.0 - p)))
            if n_event > 0:
                # 重复候选到足够数量；每次 __getitem__ 的 mask 随机，重复仍有差异
                pool = list(event_candidates)
                rng2 = random.Random(seed + 1)
                while len(pool) < n_event:
                    chunk = list(event_candidates)
                    rng2.shuffle(chunk)
                    pool.extend(chunk)
                rng2.shuffle(pool)
                self.samples = base_samples + pool[:n_event]
                self.n_event_samples = n_event

    # ------------------------------------------------------------------ 事件
    def _load_event_map(self, events_file):
        if not events_file:
            return {}
        path = Path(events_file)
        if not path.is_absolute():
            path = self.manifest_path.parent / path
        if not path.exists():
            print(f"[rectifier] events_file 不存在，忽略: {path}", flush=True)
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        out = {}
        for key, value in raw.items():
            out[self._event_key(key)] = value
        return out

    @staticmethod
    def _event_key(key: str) -> str:
        key = str(key).replace("\\", "/").strip()
        return key[:-4] if key.endswith(".csv") else key

    def _clip_events(self, rec: Dict, clip: Dict) -> List[tuple[int, str]]:
        raw = rec.get("events")
        if not raw:
            for key in (rec.get("csv"), f"{rec.get('source')}/{rec.get('clip')}",
                        rec.get("clip")):
                if key is None:
                    continue
                raw = self._event_map.get(self._event_key(str(key)))
                if raw:
                    break
        events = []
        for item in raw or []:
            if isinstance(item, dict):
                frame = int(item.get("frame", -1))
                typ = str(item.get("type", "bounce"))
            else:
                frame, typ = int(item), "bounce"
            if 0 <= frame < clip["n"]:
                events.append((frame, typ))
        if not events and self.auto_events:
            events = self._auto_events(clip)
        return events

    def _auto_events(self, clip: Dict) -> List[tuple[int, str]]:
        """从 GT 轨迹自动找落点：y 的局部极大（图像坐标向下）+ prominence。"""
        y = clip["gt"][:, 1]
        vis = clip["gt_vis"]
        n = clip["n"]
        out = []
        for t in range(2, n - 2):
            if not (vis[t] > 0 and vis[t - 1] > 0 and vis[t + 1] > 0):
                continue
            if not (y[t] > y[t - 1] and y[t] >= y[t + 1]):
                continue
            lo, hi = max(0, t - 5), min(n, t + 6)
            prominence = y[t] - min(y[lo:t + 1].min(), y[t:hi].min())
            if prominence >= self.event_min_prominence:
                out.append((t, "bounce"))
        return out

    def _event_window_samples(self, ci: int, clip: Dict, events) -> List[tuple[int, int, int]]:
        """为每个事件生成若干窗口起点，保证事件在窗口内且两侧有上下文。"""
        L, n = self.seq_len, clip["n"]
        if n < L:
            return []
        out = []
        for frame, typ in events:
            if typ not in self.event_types or not clip["gt_vis"][frame]:
                continue
            center = frame - L // 2
            lo = max(0, center - self.event_jitter)
            hi = min(n - L, center + self.event_jitter)
            if hi < lo:
                continue
            for s in range(lo, hi + 1):
                ei = frame - s
                if not (0 <= ei < L):
                    continue
                # 至少保留 event_context 帧单侧上下文（尖点最多 ±span_hi）
                if ei < self.event_context or L - 1 - ei < self.event_context:
                    continue
                out.append((ci, s, ei))
        return out

    def _tip_mask(self, ei: int) -> np.ndarray | None:
        """挖掉尖点 ±k 帧，并保证两侧各留 event_context 帧。"""
        L = self.seq_len
        lo, hi = self.bounce_mask_span
        k = int(np.random.randint(lo, hi + 1))
        k = min(k, ei - self.event_context, L - 1 - ei - self.event_context)
        if k < 0:
            return None
        m = np.zeros(L, np.float32)
        m[ei - k:ei + k + 1] = 1.0
        return m

    # ------------------------------------------------------------------ 读取
    def _load_csv(self, path: Path, rec: Dict):
        if not path.exists():
            return None
        width = float(rec.get("width") or 0)
        height = float(rec.get("height") or 0)
        rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
        if len(rows) < self.seq_len:
            return None
        if width <= 0 or height <= 0:
            width, height = 1920.0, 1080.0
        n = len(rows)
        pred = np.zeros((n, 2), np.float32)
        gt = np.zeros((n, 2), np.float32)
        vis_pred = np.zeros(n, np.float32)
        gt_vis = np.zeros(n, np.float32)
        real_mask = np.zeros(n, np.float32)
        for i, r in enumerate(rows):
            try:
                x = float(r.get("x") or 0.0)
                y = float(r.get("y") or 0.0)
            except ValueError:
                x = y = 0.0
            pred[i] = (x / width, y / height)
            vis_pred[i] = float(r.get("vis") or 0)
            try:
                gx = float(r.get("gt_x") or 0.0)
                gy = float(r.get("gt_y") or 0.0)
            except ValueError:
                gx = gy = 0.0
            gt[i] = (gx / width, gy / height)
            gt_vis[i] = float(r.get("gt_vis") or 0)
            real_mask[i] = float(r.get("inpaint_mask") or 0)
        return {"n": n, "pred": pred, "gt": gt, "vis_pred": vis_pred,
                "gt_vis": gt_vis, "real_mask": real_mask,
                "width": width, "height": height}

    def _contiguous_mask(self) -> np.ndarray:
        """随机挖 1~2 段连续空洞，长度 1..mask_max_gap（含贴窗口边缘的段）。"""
        L = self.seq_len
        m = np.zeros(L, np.float32)
        n_spans = 1 if np.random.random() < 0.7 else 2
        cap = max(1, min(self.mask_max_cover, L - 2))  # 至少留 2 帧上下文
        total = 0
        for _ in range(n_spans):
            room = cap - total
            if room <= 0:
                break
            gl = int(np.random.randint(1, max(1, min(self.mask_max_gap, room)) + 1))
            if np.random.random() < self.mask_edge_prob:
                s = 0 if np.random.random() < 0.5 else L - gl
            else:
                s = int(np.random.randint(0, L - gl + 1))
            m[s:s + gl] = 1.0
            total += gl
        return m

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        ci, s, ev_local = self.samples[idx]
        c = self.clips[ci]
        e = s + self.seq_len
        pred = c["pred"][s:e].copy()
        gt = c["gt"][s:e].copy()
        vis = c["gt_vis"][s:e]
        pred_vis = c["vis_pred"][s:e]
        real = c["real_mask"][s:e]

        # 选择输入源：预测轨迹（默认）或 GT 轨迹。目标始终是 gt。
        base = pred
        force_mask = None
        if self.is_train and self.gt_input_prob > 0 and np.random.random() < self.gt_input_prob:
            base = gt.copy()
            # GT 不可见的帧退回预测；两边都没有坐标的帧强制当洞（mask=1）
            miss = vis <= 0
            base[miss] = pred[miss]
            both = miss & (pred_vis <= 0)
            if both.any():
                force_mask = both
            if self.gt_input_noise > 0:
                noise = np.random.normal(0.0, self.gt_input_noise, base.shape)
                base = np.clip(base.astype(np.float32) + noise, 0.0, 1.0)

        mask = np.zeros(self.seq_len, np.float32)
        if self.use_real_mask:
            mask = np.maximum(mask, real * vis)
        if self.is_train and self.augment_random_mask:
            done = False
            # 事件感知：把落点尖点本身挖掉，两侧保留上下文
            if (self.mask_mode == "event_mixed" and 0 <= ev_local < self.seq_len
                    and np.random.random() < self.bounce_mask_prob):
                tip = self._tip_mask(ev_local)
                if tip is not None:
                    mask = np.maximum(mask, tip * vis)
                    # 尖点之外再叠一段随机空洞，避免训练分布只有"尖点"
                    if np.random.random() < self.extra_mask_prob:
                        extra = (self._contiguous_mask()
                                 if np.random.random() < self.contiguous_prob
                                 else (np.random.random(self.seq_len) < self.mask_ratio
                                       ).astype(np.float32))
                        mask = np.maximum(mask, extra * vis)
                    done = True
            if not done and self.mask_ratio > 0:
                use_contiguous = (
                    self.mask_mode == "contiguous"
                    or (self.mask_mode in ("mixed", "event_mixed")
                        and np.random.random() < self.contiguous_prob))
                if use_contiguous:
                    rand = self._contiguous_mask()
                else:
                    rand = (np.random.random(self.seq_len) < self.mask_ratio
                            ).astype(np.float32)
                mask = np.maximum(mask, rand * vis)
        if force_mask is not None:
            # 既没有 GT 也没有预测坐标：输入必须是 (0,0)+mask=1，
            # 否则会被当成画面左上角的一个真实点。loss 仍由 valid(=mask*gt_vis) 排除。
            mask[force_mask] = 1.0
        if self.is_train and not np.any(mask):
            # 保证每个训练样本至少有一个可监督点
            cand = np.where(vis > 0)[0]
            if len(cand):
                mask[np.random.choice(cand)] = 1.0

        coords_in = base * (1.0 - mask[:, None])
        return {
            "coords_in": torch.from_numpy(coords_in.astype(np.float32)),
            "coords_pred": torch.from_numpy(pred.astype(np.float32)),
            "mask": torch.from_numpy(mask[:, None].astype(np.float32)),
            "coords_gt": torch.from_numpy(gt.astype(np.float32)),
            "valid": torch.from_numpy((mask * vis).astype(np.float32)),
            "pred_vis": torch.from_numpy(pred_vis.astype(np.float32)),
            "gt_vis": torch.from_numpy(vis.astype(np.float32)),
            "event_idx": torch.tensor(ev_local, dtype=torch.long),
        }
