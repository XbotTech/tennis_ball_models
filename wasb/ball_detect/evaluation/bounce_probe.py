"""训练期落点探针：固定 bounce 事件，抹掉 ±N 帧，用人工 GT 评分。

每个 epoch 调用 `run()` 得到 5/4/3/2 的误差，`render_sweep()` 输出和
`v_bounce_sweep.png` 同款的 2x2 对比图（GT / 线性插值 / rectifier）。

N 是单边帧数：抹掉 [b-N, b+N]，共 2N+1 帧（含落点本身）。
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from ball_detect.engine.infer_heatmap import _linear_fill_for_mask
from ball_detect.models.rectifier import _window_starts

GREEN, MAGENTA, WHITE, GRAY = (0, 255, 0), (255, 0, 255), (255, 255, 255), (160, 160, 160)


def _load_records(merged: Path):
    path = merged / "records.jsonl" if merged.is_dir() else merged
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("source") == "tennis_video_20261010":
            out[rec["video_id"].split("/")[-1]] = rec
    return out


def _find_gt(gt_root: Path, stem: str):
    for d in sorted(glob.glob(str(gt_root / f"*{stem}*"))):
        files = sorted(glob.glob(str(Path(d) / "gt" / "*.json")))
        if files:
            return json.loads(Path(files[0]).read_text(encoding="utf-8"))
    return None


def _gt_frames(gt):
    vis = {}
    for b in gt.get("ball_positions", []):
        if b.get("visibility") == "visible" and b.get("image_xy_px") is not None:
            xy = b["image_xy_px"]
            if len(xy) == 2 and np.isfinite(xy).all():
                vis[int(b["frame_index"])] = (float(xy[0]), float(xy[1]))
    bounces = [int(e["frame_index"]) for e in gt.get("events", [])
               if e.get("event") == "bounce"]
    return vis, bounces


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


@torch.no_grad()
def _rectify_batch(model, preds, mask, width, height, seq_len, device, batch=256):
    """和 rectify_sequence 等价，但把所有滑窗合成一个 batch 前向。"""
    n = len(preds)
    if n == 0:
        return []
    arr = torch.zeros(n, 2)
    for i, p in enumerate(preds):
        if p is not None and not mask[i]:
            arr[i, 0] = float(p[0]) / max(width, 1.0)
            arr[i, 1] = float(p[1]) / max(height, 1.0)
    m = torch.tensor(mask, dtype=torch.float32).unsqueeze(-1)
    if n < seq_len:
        pad = seq_len - n
        arr = torch.cat([arr, arr[-1:].repeat(pad, 1)], 0)
        m = torch.cat([m, torch.zeros(pad, 1)], 0)
    acc = torch.zeros(n, 2)
    cnt = torch.zeros(n)
    starts = _window_starts(arr.shape[0], seq_len, 1)
    for b0 in range(0, len(starts), batch):
        ss = starts[b0:b0 + batch]
        xs = torch.stack([arr[s:s + seq_len] for s in ss]).to(device)
        ms = torch.stack([m[s:s + seq_len] for s in ss]).to(device)
        ys = model(xs, ms).cpu()
        for k, s in enumerate(ss):
            for j in range(seq_len):
                t = s + j
                if t < n and mask[t]:
                    acc[t] += ys[k, j]
                    cnt[t] += 1
    out = [None] * n
    for t in range(n):
        if mask[t] and cnt[t] > 0:
            out[t] = (float(acc[t, 0] / cnt[t]) * width,
                      float(acc[t, 1] / cnt[t]) * height)
    return out


class BounceProbe:
    def __init__(self, merged, gt_root, stem: str, bounces=None,
                 radii=(5, 4, 3, 2), seq_len: int = 32, device: str = "cuda:4",
                 video=None):
        records = _load_records(Path(merged))
        rec = records.get(stem)
        if rec is None:
            raise ValueError(f"probe: merged 里找不到 {stem}")
        gt = _find_gt(Path(gt_root), stem)
        if gt is None:
            raise ValueError(f"probe: 找不到 {stem} 的 GT")
        self.stem = stem
        self.w = float(gt.get("width") or 1920)
        self.h = float(gt.get("height") or 1080)
        self.gt, all_bounces = _gt_frames(gt)
        self.bounces = [int(b) for b in (bounces or all_bounces)]
        self.radii = [int(n) for n in radii]
        self.seq_len = int(seq_len)
        self.device = device
        self.video = Path(video) if video else None
        feats = np.asarray(rec["features"], dtype=np.float32)
        self.preds = [(float(x) * self.w, float(y) * self.h) for x, y in feats]
        self._last = {}

    @property
    def gt_coverage(self):
        return len(self.gt)

    # ------------------------------------------------------------------ 预测
    def _predict(self, model, b: int, n: int):
        """返回局部片段的 rect/interp 坐标（尚未映射回全长）。"""
        lo, hi = max(0, b - n), min(len(self.preds), b + n + 1)
        pad = max(4 * self.seq_len, 2 * n + self.seq_len)
        s0, s1 = max(0, b - pad), min(len(self.preds), b + pad)
        sub = self.preds[s0:s1]
        sub_mask = [lo <= s0 + k < hi for k in range(len(sub))]
        rect = _rectify_batch(model, sub, sub_mask, self.w, self.h,
                              self.seq_len, self.device)
        sub_masked = [None if sub_mask[k] else sub[k] for k in range(len(sub))]
        interp = _linear_fill_for_mask(sub_masked, sub_mask, max_gap=2 * n + 1)
        return {"lo": lo, "hi": hi, "s0": s0, "rect": rect, "interp": interp}

    def _metrics(self, b: int, n: int, pred):
        targets = [t for t in range(pred["lo"], pred["hi"]) if t in self.gt]
        if not targets:
            return None
        e_r, e_i = [], []
        for t in targets:
            k = t - pred["s0"]
            if pred["rect"][k] is None:
                continue
            e_r.append(_dist(pred["rect"][k], self.gt[t]))
            if pred["interp"][k] is not None:
                e_i.append(_dist(pred["interp"][k], self.gt[t]))
        bounce_r = bounce_i = None
        if b in self.gt:
            k = b - pred["s0"]
            if pred["rect"][k] is not None:
                bounce_r = _dist(pred["rect"][k], self.gt[b])
            if pred["interp"][k] is not None:
                bounce_i = _dist(pred["interp"][k], self.gt[b])
        return {"n": len(e_r),
                "rect": float(np.mean(e_r)) if e_r else None,
                "interp": float(np.mean(e_i)) if e_i else None,
                "bounce_rect": bounce_r,
                "bounce_interp": bounce_i}

    def run(self, model) -> dict:
        was_training = model.training
        model.eval()
        out = {}
        self._last = {}
        for b in self.bounces:
            out[str(b)] = {}
            self._last[b] = {}
            for n in self.radii:
                pred = self._predict(model, b, n)
                self._last[b][n] = pred
                out[str(b)][str(n)] = self._metrics(b, n, pred)
        if was_training:
            model.train()
        return out

    @staticmethod
    def format(result: dict) -> str:
        parts = []
        for _, by_n in result.items():
            for n in ("5", "4", "3", "2"):
                r = by_n.get(n)
                if not r or r["bounce_rect"] is None:
                    continue
                i = r["bounce_interp"]
                parts.append(f"±{n}:{r['bounce_rect']:.1f}"
                             + (f"/{i:.1f}" if i is not None else ""))
        return " ".join(parts)

    # ------------------------------------------------------------------ 画图
    def render_sweep(self, model, out_path, context: int = 20, scale: int = 0):
        """2x2 对比图（±5/4/3/2），和图例横条；没有 video 时跳过。"""
        if self.video is None or not Path(self.video).exists():
            return None
        b = self.bounces[0]
        cap = cv2.VideoCapture(str(self.video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, b)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return None

        # 复用 run() 的结果，避免画图时再前向一遍
        preds = self._last.get(b)
        if preds is None:
            preds = {n: self._predict(model, b, n) for n in self.radii}
        # 裁剪范围：落点前后一段轨迹（能看清进出落点的趋势），但不取整段视频
        bbox_ctx = max(self.radii) + 3
        xs, ys = [], []
        for t in range(max(0, b - bbox_ctx), min(len(self.preds), b + bbox_ctx + 1)):
            if t in self.gt:
                xs.append(self.gt[t][0]); ys.append(self.gt[t][1])
            if self.preds[t] is not None:
                xs.append(self.preds[t][0]); ys.append(self.preds[t][1])
        for p in preds.values():
            for seq in (p["rect"], p["interp"]):
                for k, q in enumerate(seq):
                    t = p["s0"] + k
                    if q is not None and p["lo"] <= t < p["hi"]:
                        xs.append(q[0]); ys.append(q[1])
        if not xs:
            return None
        margin = 45
        x0 = int(max(0, min(xs) - margin)); x1 = int(min(frame.shape[1], max(xs) + margin))
        y0 = int(max(0, min(ys) - margin)); y1 = int(min(frame.shape[0], max(ys) + margin))
        if scale <= 0:   # 自动选择缩放，让单格约 500px
            scale = 3 if max(x1 - x0, y1 - y0) <= 260 else 2
        crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)

        def px(p):
            return (int(round((p[0] - x0) * scale)), int(round((p[1] - y0) * scale)))

        tiles = []
        for n in self.radii:
            p = preds[n]
            panel = np.full((crop.shape[0] + 28, crop.shape[1], 3), 25, np.uint8)
            panel[28:] = crop
            # 逐帧轨迹（merged：reviewed 帧是 GT，其余是模型预测）
            tp = [(t, self.preds[t]) for t in range(max(0, b - context),
                  min(len(self.preds), b + context + 1)) if self.preds[t] is not None]
            for k in range(1, len(tp)):
                if tp[k][0] - tp[k - 1][0] == 1:
                    a, bb = px(tp[k - 1][1]), px(tp[k][1])
                    cv2.line(panel, (a[0], a[1] + 28), (bb[0], bb[1] + 28),
                             GRAY, 1, cv2.LINE_AA)
            for t, q in tp:
                a = px(q)
                if p["lo"] <= t < p["hi"]:
                    cv2.circle(panel, (a[0], a[1] + 28), 4, WHITE, 1, cv2.LINE_AA)
                else:
                    cv2.circle(panel, (a[0], a[1] + 28), 3, WHITE, -1, cv2.LINE_AA)
            # interp / rect
            for seq, color in ((p["interp"], GREEN), (p["rect"], MAGENTA)):
                pts = [q for k, q in enumerate(seq)
                       if q is not None and p["lo"] <= p["s0"] + k < p["hi"]]
                for k in range(1, len(pts)):
                    a, bb = px(pts[k - 1]), px(pts[k])
                    cv2.line(panel, (a[0], a[1] + 28), (bb[0], bb[1] + 28), color, 2, cv2.LINE_AA)
                for q in pts:
                    a = px(q)
                    cv2.circle(panel, (a[0], a[1] + 28), 5, color, -1, cv2.LINE_AA)
            m = self._metrics(b, n, p)
            if m and m["bounce_rect"] is not None:
                txt = (f"+/-{n} ({2*n+1} frames)  @f{b} "
                       f"rect {m['bounce_rect']:.1f} / interp "
                       f"{(m['bounce_interp'] or float('nan')):.1f} px")
            else:
                txt = f"+/-{n} ({2*n+1} frames)"
            cv2.putText(panel, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(panel)

        h, w = tiles[0].shape[:2]
        gap, header = 6, 28
        grid = np.full((header + 2 * h + 3 * gap, 2 * w + 3 * gap, 3), 35, np.uint8)
        xx = gap + 8
        for txt, c in (("trajectory (hollow = masked)", WHITE),
                       ("linear interp", GREEN), ("rectifier", MAGENTA)):
            cv2.circle(grid, (xx + 6, header // 2), 6, c, -1, cv2.LINE_AA)
            cv2.putText(grid, txt, (xx + 18, header // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, c, 1, cv2.LINE_AA)
            xx += 300
        for i, tile in enumerate(tiles):
            r, c = divmod(i, 2)
            yy = header + gap + r * (h + gap)
            xxx = gap + c * (w + gap)
            grid[yy:yy + h, xxx:xxx + w] = tile
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), grid)
        return out_path
