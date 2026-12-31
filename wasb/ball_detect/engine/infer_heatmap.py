"""热图球检测模型视频推理 + 可视化（**统一 court_sense / ai_coach_infer 口径**）。

面向 WASB HRNet（官方 / 微调），归一化可切 none(/255) 或 imagenet(mean/std，默认)。

统一后的推理口径（与 court_sense 的 track_ball_trt → ai_coach_infer
``WASBBallDetector`` 逐项对齐）：

- 几何：**letterbox**（等比缩放 + 居中灰边；与训练数据管线一致。
  court_sense/ai_coach_infer 用 resize_exact，16:9 下等价，非 16:9 时刻意保留差异）
- 颜色/归一化：BGR→RGB、/255、ImageNet mean/std
- 默认按模型帧数非重叠推理，center 和 all 用于历史对照
- 解码：``concomp`` 多候选（阈值 0.5）
- 跟踪：**默认开启** ``OnlineTracker``（max_disp=300 距离过滤 + 选最高分）
- 补帧：**默认开启** ``fill_gaps``（<=5 帧的连续丢帧线性插值，仅影响轨迹连续性/可视化）

用法::

    python -m ball_detect.engine.infer_heatmap \
        --source video.mp4 --weights runs/.../best_f1.pt

    # 需要原始逐帧检测、不做轨迹过滤时：
    ... --no-track
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch

from ball_detect.letterbox import (LetterboxTransform, apply_letterbox,
                                   build_letterbox_transform)
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.postprocessors.decode import decode_dets
from ball_detect.models.postprocessors.consensus import agreed_side
from ball_detect.models.postprocessors.tracker import OnlineTracker
from ball_detect.models.rectifier import load_rectifier, rectify_sequence
from ball_detect.gap_fill import (fill_gaps as _fill_gaps,
                                  gap_mask as _gap_mask,
                                  linear_fill_for_mask as _linear_fill_for_mask)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
H, W = 288, 512
COLOR = (0, 0, 255)  # red (BGR)
BALL_RADIUS = 8
TRAIL_LEN = 30


def load_model(path: str, device):
    """加载三帧、五帧或七帧 HRNet：推理优先 EMA（model_ema），其次非 EMA（model），再次官方（model_state_dict）。"""
    d = torch.load(path, map_location="cpu", weights_only=False)
    if "model_ema" in d and isinstance(d["model_ema"], dict):
        sd = {k.replace("hrnet.", ""): v for k, v in d["model_ema"].items()}
    elif "model" in d and isinstance(d["model"], dict):
        sd = {k.replace("hrnet.", ""): v for k, v in d["model"].items()}
    else:
        sd = d.get("model_state_dict", d)
    from ball_detect.models.wasb_checkpoint import from_state
    m = from_state(sd).to(device).eval()
    if (m._frames_in, m._frames_out) not in ((3, 3), (5, 3), (5, 5), (7, 5), (7, 7)):
        raise ValueError("Video mode supports 3, 5 or 7 input frames")
    m.geometry = d.get("geometry") or {}
    m.decode_threshold = float(d.get("inference", {}).get("threshold", .5))
    m.consensus_radius = float(d.get("inference", {}).get("consensus_radius", 0.))
    return m


def _video_geometry(model, ow, oh):
    geometry = getattr(model, "geometry", {})
    width, height = geometry.get("width", W), geometry.get("height", H)
    lb = build_letterbox_transform(ow, oh, width, height,
                                    halfpixel=geometry.get("halfpixel", False))
    # Only for the measured 1080p -> 640 legacy path. Never stack with a
    # pixel-center checkpoint. The correction is in original image pixels.
    calibrate = getattr(model, "legacy_x_calibration", False)
    if calibrate and (lb.halfpixel or (ow, oh, width, height) != (1920, 1080, 640, 360)):
        raise ValueError("--legacy-x-calibration 仅适用于旧权重 1920x1080 -> 640x360")

    def to_raw(dets):
        out = []
        for det in dets:
            x, y = lb.model_to_raw(*det["xy"])
            out.append({**det, "xy": (x + 1.0 if calibrate else x, y)})
        return out

    return lb, to_raw


def preprocess(frames, device, normalize: str, lb: LetterboxTransform | None = None):
    """3 帧 [H,W,3] BGR -> (1, 9, H, W)。none=/255；imagenet=(/255-mean)/std。

    几何变换保持 **letterbox**（等比缩放 + 居中灰边），与训练数据管线一致；
    16:9 输入下与 ``cv2.resize`` 逐像素等价，竖屏/超宽输入不改变几何。
    （court_sense/ai_coach_infer 用的是 resize_exact，非 16:9 时两者不同；
    这是刻意保留的差异，避免推理与训练口径不一致。）

    Returns:
        ``(x, lb)``：模型输入张量 + ``LetterboxTransform``。调用方**必须**用
        ``lb.model_to_raw()`` 把热图坐标映射回原图。
    """
    if lb is None:
        lb = build_letterbox_transform(frames[0].shape[1], frames[0].shape[0], W, H)
    imgs = []
    for f in frames:
        img = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        img = apply_letterbox(img, lb)
        imgs.append(img.astype(np.float32) / 255.0)
    x = np.concatenate(imgs, axis=2)  # (H, W, 9)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)  # (1, 9, H, W)
    if normalize == "imagenet":
        mean9 = np.tile(MEAN, len(frames)).reshape(1, -1, 1, 1)
        std9 = np.tile(STD, len(frames)).reshape(1, -1, 1, 1)
        x = (x - torch.from_numpy(mean9)) / torch.from_numpy(std9)
    return x.to(device), lb


def process_video(model, video_path, out_path, device, normalize="imagenet",
                  threshold=0.5, use_track=True, max_disp=300.0, max_frames=0,
                  protocol="nonoverlap", aggregate="best", decode_mode="concomp",
                  dark_blur_kernel=11, fill_gaps=True, fill_gap_max=5,
                  pred_gate=False, motion_prior=False,
                  direction_gate=False, select_mode="default",
                  score_override=False, static_suppress=True,
                  draw_all_candidates=False, pred_csv=None,
                  rectifier=None, rectifier_seq_len=16, rectify_max_gap=10,
                  rectify_y_th=0.05, compare_fill=False, compare_csv=None,
                  candidates_on_top=False, ball_radius=BALL_RADIUS,
                  compare_dot_radius=8, consensus_radius=None):
    # 输入支持视频，也支持帧目录（clip 目录或 clip/frames 目录），
    # 后者用于直接审查训练/验证集，避免先合成视频再推理。
    src = Path(video_path)
    frame_ids = None
    if src.is_dir():
        frame_dir = src / "frames" if (src / "frames").is_dir() else src
        exts = (".png", ".jpg", ".jpeg")
        frame_paths = sorted(p for p in frame_dir.iterdir()
                             if p.suffix.lower() in exts)
        if not frame_paths:
            raise RuntimeError(f"no frames in: {frame_dir}")
        frames = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in frame_paths]
        if all(p.stem.isdigit() for p in frame_paths):
            frame_ids = [int(p.stem) for p, f in zip(frame_paths, frames) if f is not None]
        frames = [f for f in frames if f is not None]
        if not frames:
            raise RuntimeError(f"cannot read frames in: {frame_dir}")
        fps = 30.0
        oh, ow = frames[0].shape[:2]
    else:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
    lb, _to_raw = _video_geometry(model, ow, oh)

    n = len(frames)
    if max_frames > 0:
        n = min(n, max_frames)
        frames = frames[:n]
    if not n or (protocol != "nonoverlap" and n < 3):
        return 0

    if consensus_radius is None:
        consensus_radius = getattr(model, "consensus_radius", 0.) if protocol == "center" and decode_mode == "concomp" else 0.
    if consensus_radius < 0 or (consensus_radius and (protocol != "center" or decode_mode != "concomp")):
        raise ValueError("consensus requires center + concomp and a nonnegative radius")

    def window(t):
        radius = getattr(model, "_frames_in", 3) // 2
        indices = [min(n - 1, max(0, i)) for i in range(t - radius, t + radius + 1)]
        if radius >= 2 and frame_ids is not None:
            # Extend the common three-frame window one neighbor at a time.
            for direction in (-1, 1):
                edge = indices[radius + direction]
                for distance in range(2, radius + 1):
                    pos = radius + direction * distance
                    if frame_ids[indices[pos]] - frame_ids[edge] != direction:
                        indices[pos] = edge
                    edge = indices[pos]
        return [frames[i] for i in indices]

    nout = getattr(model, "_frames_out", 3)
    mid = nout // 2
    # 第一遍：推理，累积每帧候选
    det_results = {}
    with torch.no_grad():
        if protocol == "nonoverlap":
            from ball_detect.engine.temporal_windows import windows
            if aggregate != "best":
                raise ValueError("Heatmap averaging requires --protocol all")
            for ids, real in windows(range(n), getattr(model, "_frames_in", 3), nout, frame_ids):
                x, _ = preprocess([frames[t] for t in ids], device, normalize, lb=lb)
                out = model(x)
                if isinstance(out, dict):
                    out = out[0]
                if out.shape[:2] != (1, nout):
                    raise ValueError(f"Unexpected WASB output {out.shape}")
                hms = torch.sigmoid(out[0, :len(real)]).cpu().numpy()
                for t, hm in zip(real, hms):
                    det_results[t] = _to_raw(decode_dets(
                        hm, decode_mode, threshold, blur_kernel_size=dark_blur_kernel))
        elif protocol == "all" and aggregate == "average":
            # All outputs + 热图级加权平均（TrackNet 式：中心加权高斯，同帧多热图平均后再解码）
            heatmaps_by_frame = {}
            for i in range(n - nout + 1):
                x, _ = preprocess(window(i + mid), device, normalize, lb=lb)
                out = model(x)
                if isinstance(out, dict):
                    out = out[0]
                hms = torch.sigmoid(out)[0].cpu().numpy()  # [3, H, W]
                for j in range(nout):
                    w = float(np.exp(-((j - mid) ** 2) / 2.0))  # center=1, sigma=1
                    heatmaps_by_frame.setdefault(i + j, []).append((hms[j], w))
            for t, items in heatmaps_by_frame.items():
                merged = np.average([hm for hm, _ in items], axis=0,
                                    weights=[w for _, w in items])
                dets = decode_dets(merged, decode_mode, threshold,
                                   blur_kernel_size=dark_blur_kernel)
                det_results[t] = _to_raw(dets)
        elif protocol == "all":
            # All outputs + det 级（官方 WASB：解码每个热图 → 累积 dets → tracker 选最优）
            for i in range(n - nout + 1):
                x, _ = preprocess(window(i + mid), device, normalize, lb=lb)
                out = model(x)
                if isinstance(out, dict):
                    out = out[0]
                hms = torch.sigmoid(out)[0].cpu().numpy()  # [3, H, W]
                for j in range(nout):
                    dets = decode_dets(hms[j], decode_mode, threshold,
                                       blur_kernel_size=dark_blur_kernel)
                    det_results.setdefault(i + j, []).extend(_to_raw(dets))
        else:
            # Center：逐帧 [t-1,t,t+1]（边界 clamp），只取中间帧（历史对照）
            # mid+1 from the preceding window and mid-1 from the following one both predict t.
            earlier_by_frame = {}
            added = 0
            for t in range(n):
                x, _ = preprocess(window(t), device, normalize, lb=lb)
                out = model(x)
                if isinstance(out, dict):
                    out = out[0]
                hm = torch.sigmoid(out[0, mid]).cpu().numpy()
                dets = decode_dets(hm, decode_mode, threshold,
                                   blur_kernel_size=dark_blur_kernel)
                det_results[t] = _to_raw(dets)
                if consensus_radius:
                    # Never use clamped edge windows as independent evidence.
                    if 1 <= t <= n - 2:
                        # At window center t, mid-1 points to t-1. Its match is mid+1 at center t-2.
                        previous = earlier_by_frame.pop(t - 1, None)
                        earlier_by_frame[t + 1] = out[0, mid + 1].clone()
                        if (t >= 3 and not det_results[t - 1] and previous is not None
                                and (frame_ids is None or frame_ids[t-3:t+2] == list(range(frame_ids[t]-3, frame_ids[t]+2)))):
                            def side(h):
                                candidates = decode_dets(h, "concomp", threshold)
                                return (candidates[0]["xy"], float(h.max()), candidates[0]) if candidates else None
                            earlier, later = torch.sigmoid(torch.stack([previous, out[0, mid - 1]])).cpu().numpy()
                            a, b = side(earlier), side(later)
                            which = agreed_side(a, b, consensus_radius)
                            if which is not None:
                                det_results[t - 1] = _to_raw([(a, b)[which][2]])
                                added += 1
                if (t + 1) % 500 == 0:
                    print(f"  pass1 {t + 1}/{n}", flush=True)

    if consensus_radius:
        print(f"consensus radius={consensus_radius} added={added} before tracking")

    # 第二遍：按帧顺序 tracker 选最优（或取最高分）
    tracker = (OnlineTracker(max_disp, predict_reacquire=pred_gate,
                             motion_prior=motion_prior,
                             frame_size=(ow, oh),
                             direction_gate=direction_gate,
                             select_mode=select_mode,
                             score_override=score_override,
                             static_suppress=static_suppress)
               if use_track else None)
    fly_flags = [False] * n
    preds_seq = []
    for t in range(n):
        preds = det_results.get(t, [])
        if tracker is not None:
            xy, visi = tracker.update(preds)
            preds_seq.append(tuple(xy) if visi else None)
        else:
            preds_seq.append(tuple(max(preds, key=lambda d: d["score"])["xy"]) if preds else None)

    # 轨迹修正（与 TrackNetV3 一致）：只重算 visibility=0 的连续空洞，
    # 不处理飞点；只替换 mask=1 的帧，其余原样保留。
    # compare_fill=True 时额外算一份"同 mask 的线性插值"，仅用于叠加可视化。
    orig_seq = list(preds_seq)
    rmask = None
    compare_interp = None
    if rectifier is not None:
        rmask = _gap_mask(preds_seq, rectify_max_gap, oh, rectify_y_th)
        if any(rmask):
            if compare_fill:
                compare_interp = _linear_fill_for_mask(
                    orig_seq, rmask, max_gap=rectify_max_gap)
            preds_seq = rectify_sequence(
                rectifier, preds_seq, rmask, ow, oh,
                seq_len=rectifier_seq_len, device=device)
            print(f"[rectify] gap_frames={sum(rmask)}", flush=True)
    if compare_fill and compare_csv and rmask is not None:
        with open(compare_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "det_x", "det_y", "gap",
                        "interp_x", "interp_y", "rect_x", "rect_y"])
            for t in range(n):
                p0 = orig_seq[t]
                pi = compare_interp[t] if compare_interp is not None else None
                pr = preds_seq[t]
                w.writerow([t,
                            f"{p0[0]:.2f}" if p0 else "",
                            f"{p0[1]:.2f}" if p0 else "",
                            int(bool(rmask[t])),
                            f"{pi[0]:.2f}" if pi else "",
                            f"{pi[1]:.2f}" if pi else "",
                            f"{pr[0]:.2f}" if pr else "",
                            f"{pr[1]:.2f}" if pr else ""])

    # 60 model px 是实测真实单帧最大位移（motion.py 的 v_max），折算回原图，
    # 补帧用它做物理上限。画轨迹用更严的 30 px：换目标造成的跨帧大跳（实测
    # ~59 model px）会画出蜘蛛网，断线比连一条假轨迹更可读。
    max_step_raw = 60.0 / lb.scale if lb.scale > 0 else None
    trail_step_raw = 30.0 / lb.scale if lb.scale > 0 else None

    # 补帧前的真实检测点：轨迹线只用它画。补出来的点只用来画圆点，
    # 否则换目标时 fill_gaps 会把 B→A 的跳变插值成一串"合理"的线。
    trail_preds = list(preds_seq)

    # 断点补帧（与 court_sense 的 fill_gaps 一致）：只补 <=max_gap 的连续丢帧，
    # 只用于轨迹连续性/可视化，不改变真实检测点。
    if fill_gaps:
        preds_seq = _fill_gaps(preds_seq, max_gap=fill_gap_max,
                               blocked=fly_flags, max_step=max_step_raw)
    if pred_csv:
        with open(pred_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "x", "y", "fly"])
            for t, p in enumerate(preds_seq):
                w.writerow([t, f"{p[0]:.2f}" if p else "",
                            f"{p[1]:.2f}" if p else "",
                            int(fly_flags[t]) if p else 0])

    # 第三遍：画轨迹 + 写视频
    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264",
                                pixelformat="yuv420p", macro_block_size=1)
    history = []          # [(frame, (x, y))]
    cmp_hist_i, cmp_hist_r = [], []   # 对照模式：线性插值 / rectifier
    max_link_gap = 3

    def _draw_concomp(vis, dets, selected=None):
        for d in dets:
            cx, cy = d["xy"]
            cv2.circle(vis, (int(round(cx)), int(round(cy))), 5,
                       (255, 255, 0), -1, cv2.LINE_AA)
        if selected is not None:
            cv2.circle(vis, (int(round(selected[0])), int(round(selected[1]))),
                       ball_radius, COLOR, -1, cv2.LINE_AA)
        cv2.putText(vis, f"cyan: all concomp candidates ({len(dets)})",
                    (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 0), 1, cv2.LINE_AA)

    for t in range(n):
        pred = preds_seq[t]
        real = trail_preds[t]

        vis = frames[t].copy()
        dets_t = det_results.get(t, [])
        in_cmp_gap = (compare_fill and rmask is not None and rmask[t])
        # 默认先画 concomp 候选，让红点/补点压在上面；
        # candidates_on_top=True 时改到最后画，再把选中的候选标红
        if draw_all_candidates and not candidates_on_top:
            _draw_concomp(vis, dets_t)
        if real is not None:
            history.append((t, real))
            if len(history) > TRAIL_LEN:
                history.pop(0)
            # 找最后一个断点（丢帧或跨度异常）：只画断点之后的连续段，
            # 换目标前那一小簇旧轨迹也随之丢掉，避免留下孤立红点。
            start = 0
            for k in range(1, len(history)):
                t0, p0 = history[k - 1]
                t1, p1 = history[k]
                dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if t1 - t0 != 1 or (trail_step_raw is not None
                                    and dist > trail_step_raw):
                    start = k
            if start:
                history = history[start:]
            for k in range(1, len(history)):
                t0, p0 = history[k - 1]
                t1, p1 = history[k]
                # 飞点或跨帧间隔过大：断开连线
                if t1 - t0 > max_link_gap:
                    continue
                if fly_flags[t0] or fly_flags[t1]:
                    continue
                cv2.line(vis, (int(round(p0[0])), int(round(p0[1]))),
                         (int(round(p1[0])), int(round(p1[1]))),
                         COLOR, 2, cv2.LINE_AA)
        if pred is not None:
            # 对照模式下空洞帧由绿/品红点表示，不再叠一个红点
            if fly_flags[t]:
                cv2.drawMarker(vis, (int(round(pred[0])), int(round(pred[1]))),
                               (0, 165, 255), cv2.MARKER_TILTED_CROSS,
                               20, 3, cv2.LINE_AA)
            elif not in_cmp_gap:
                cv2.circle(vis, (int(round(pred[0])), int(round(pred[1]))),
                           ball_radius, COLOR, -1, cv2.LINE_AA)
        # 对照模式：在同一批 mask 帧上画线性插值（绿点）和 rectifier（品红点）。
        # 历史点保留 TRAIL_LEN 个 mask 帧，空洞结束后仍能看到对比结果。
        if compare_fill and compare_interp is not None:
            if rmask is not None and rmask[t]:
                if compare_interp[t] is not None:
                    cmp_hist_i.append((t, compare_interp[t]))
                if preds_seq[t] is not None:
                    cmp_hist_r.append((t, preds_seq[t]))
            # 只保留最近 10 帧内的对照点，避免多段空洞的历史点糊在一起
            for hist in (cmp_hist_i, cmp_hist_r):
                while hist and (t - hist[0][0] > 10 or len(hist) > TRAIL_LEN):
                    hist.pop(0)
            for hist, color, thick, radius in (
                    (cmp_hist_i, (0, 255, 0), 2, compare_dot_radius),
                    (cmp_hist_r, (255, 0, 255), 2, compare_dot_radius)):
                for k in range(1, len(hist)):
                    t0, p0 = hist[k - 1]
                    t1, p1 = hist[k]
                    # 只连同一段连续空洞，不跨过中间的真实检测
                    if t1 - t0 != 1:
                        continue
                    cv2.line(vis, (int(round(p0[0])), int(round(p0[1]))),
                             (int(round(p1[0])), int(round(p1[1]))),
                             color, thick, cv2.LINE_AA)
                for _, p in hist:
                    cv2.circle(vis, (int(round(p[0])), int(round(p[1]))),
                               radius, color, -1, cv2.LINE_AA)
        if compare_fill:
            for text, color, y in (
                    ("red dot: detected", (0, 0, 255), 115),
                    ("green dot: linear interp", (0, 255, 0), 143),
                    ("magenta dot: rectifier", (255, 0, 255), 171)):
                cv2.putText(vis, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            color, 2, cv2.LINE_AA)
        if draw_all_candidates and candidates_on_top:
            # 全部候选画完后，把 tracker 选中的那个再标成红点（空洞帧不标）
            _draw_concomp(vis, dets_t, selected=None if in_cmp_gap else pred)
        writer.append_data(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        if (t + 1) % 300 == 0:
            print(f"  frame {t + 1}", flush=True)

    writer.close()
    return n


CENTER_COLOR = (0, 255, 0)   # 绿：center（3-in-1-out）
ALL_COLOR = (0, 0, 255)      # 红：all_best_motion（3-in-3-out + motion prior）


def process_video_overlay(model, video_path, out_path, device, normalize="imagenet",
                          threshold=0.5, use_track=True, max_disp=300.0, max_frames=0,
                          decode_mode="concomp", dark_blur_kernel=11,
                          fill_gaps=True, fill_gap_max=5, pred_gate=False,
                          pred_csv=None, rectifier=None, rectifier_seq_len=16,
                          rectify_max_gap=10, rectify_y_th=0.05):
    """同一段视频上叠加两种协议：center（绿）与 all_best_motion（红）。

    - center：3-in-1-out，逐帧取中间热图（与 ``--protocol center`` 一致）
    - all_best_motion：3-in-3-out 解码三张热图 + ``motion_prior`` 跟踪
      （与 ``--protocol all --aggregate best --motion-prior`` 一致）
    - 两者共用一次 3-in-3-out 前向；边界帧单独补两次前向
    - 只输出一个视频（绿/红叠加）和一份合并 CSV
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    lb, _to_raw = _video_geometry(model, ow, oh)

    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    n = len(frames)
    if max_frames > 0:
        n = min(n, max_frames)
        frames = frames[:n]
    if n < 3:
        return 0

    def _forward(center):
        half = getattr(model, "_frames_in", 3) // 2
        imgs = [frames[min(n - 1, max(0, j))] for j in range(center-half, center+half+1)]
        x, _ = preprocess(imgs, device, normalize, lb=lb)
        out = model(x)
        if isinstance(out, dict):
            out = out[0]
        # Compare only positions shared with the 3-output model.
        if out.shape[1] in (5, 7):
            mid = out.shape[1] // 2
            out = out[:, mid-1:mid+2]
        return torch.sigmoid(out)[0].cpu().numpy()  # [3, H, W]

    det_center: dict[int, list] = {}
    det_all: dict[int, list] = {}
    with torch.no_grad():
        for i in range(n - 2):
            hms = _forward(i + 1)
            det_center[i + 1] = _to_raw(
                decode_dets(hms[1], decode_mode, threshold,
                            blur_kernel_size=dark_blur_kernel))
            for j in range(3):
                dets = decode_dets(hms[j], decode_mode, threshold,
                                   blur_kernel_size=dark_blur_kernel)
                det_all.setdefault(i + j, []).extend(_to_raw(dets))
        # 边界帧：与 center 协议一致，用 clamp 后的 [f0,f0,f1] / [f(n-2),f(n-1),f(n-1)]
        hms = _forward(0)
        det_center[0] = _to_raw(decode_dets(hms[1], decode_mode, threshold,
                                            blur_kernel_size=dark_blur_kernel))
        hms = _forward(n-1)
        det_center[n - 1] = _to_raw(decode_dets(hms[1], decode_mode, threshold,
                                                blur_kernel_size=dark_blur_kernel))

    def _track(det_results, motion_prior):
        tracker = (OnlineTracker(max_disp, predict_reacquire=pred_gate,
                                 motion_prior=motion_prior)
                   if use_track else None)
        seq = []
        for t in range(n):
            preds = det_results.get(t, [])
            if tracker is not None:
                xy, visi = tracker.update(preds)
                seq.append(tuple(xy) if visi else None)
            else:
                seq.append(tuple(max(preds, key=lambda d: d["score"])["xy"])
                           if preds else None)
        if rectifier is not None:
            gap_mask = _gap_mask(seq, rectify_max_gap, oh, rectify_y_th)
            if any(gap_mask):
                seq = rectify_sequence(
                    rectifier, seq, gap_mask, ow, oh,
                    seq_len=rectifier_seq_len, device=device)
        if fill_gaps:
            seq = _fill_gaps(seq, max_gap=fill_gap_max)
        return seq

    seq_center = _track(det_center, motion_prior=False)
    seq_all = _track(det_all, motion_prior=True)

    if pred_csv:
        with open(pred_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "center_x", "center_y", "all_x", "all_y"])
            for t in range(n):
                pc, pa = seq_center[t], seq_all[t]
                w.writerow([t,
                            f"{pc[0]:.2f}" if pc else "",
                            f"{pc[1]:.2f}" if pc else "",
                            f"{pa[0]:.2f}" if pa else "",
                            f"{pa[1]:.2f}" if pa else ""])

    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264",
                                pixelformat="yuv420p", macro_block_size=1)
    hist_center, hist_all = [], []
    max_link_gap = 3
    for t in range(n):
        vis = frames[t].copy()
        for hist, pred, color, thick, radius, fill in (
                (hist_center, seq_center[t], CENTER_COLOR, 4, BALL_RADIUS + 3, 2),
                (hist_all, seq_all[t], ALL_COLOR, 2, BALL_RADIUS - 2, -1)):
            if pred is None:
                continue
            hist.append((t, pred))
            if len(hist) > TRAIL_LEN:
                hist.pop(0)
            for k in range(1, len(hist)):
                t0, p0 = hist[k - 1]
                t1, p1 = hist[k]
                if t1 - t0 > max_link_gap:
                    continue
                cv2.line(vis, (int(round(p0[0])), int(round(p0[1]))),
                         (int(round(p1[0])), int(round(p1[1]))),
                         color, thick, cv2.LINE_AA)
            cv2.circle(vis, (int(round(pred[0])), int(round(pred[1]))),
                       radius, color, fill, cv2.LINE_AA)
        # 图例 + 帧号（黑描边保证在亮背景上可读）
        for text, color, y in (("center", CENTER_COLOR, 30),
                               ("all_best_motion", ALL_COLOR, 58)):
            cv2.putText(vis, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        color, 2, cv2.LINE_AA)
        label = f"frame {t:04d} / {n - 1}"
        cv2.putText(vis, label, (max(0, W - 260), 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, label, (max(0, W - 260), 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        writer.append_data(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        if (t + 1) % 300 == 0:
            print(f"  frame {t + 1}", flush=True)
    writer.close()
    return n


def main():
    ap = argparse.ArgumentParser(description="热图球检测视频推理 + 可视化（流式）")
    ap.add_argument("--source", required=True,
                    help="输入视频路径，或帧目录（clip 目录 / clip/frames 目录）")
    ap.add_argument("--weights", required=True, help="模型权重（WASB HRNet 官方/微调）")
    ap.add_argument("--output", default=None, help="输出视频路径（默认 outputs/<stem>_viz.mp4）")
    ap.add_argument("--normalize", default="imagenet", choices=["none", "imagenet"],
                    help="归一化：none=只 /255，imagenet=(/255-mean)/std（默认）")
    ap.add_argument("--consensus-radius", type=float, default=None,
                    help="前后窗口一致时补漏，单位为模型像素。0 关闭，默认读取新权重的配置")
    ap.add_argument("--threshold", type=float, default=None, help="默认读取权重，旧模型用 0.5")
    ap.add_argument("--no-track", action="store_true",
                    help="关闭 online 跟踪（默认开启，与 court_sense / ai_coach_infer 一致；"
                         "max_disp=300 的距离过滤会挡掉明显跳变）")
    ap.add_argument("--no-fill-gaps", action="store_true",
                    help="关闭断点补帧（默认开启，<=5 帧的丢帧用线性插值补齐，"
                         "与 court_sense 的 --fill-gaps 一致；仅影响轨迹连续性/可视化）")
    ap.add_argument("--pred-gate", action="store_true",
                    help="开启预测重捕：丢帧后 1~2 帧用最近 3 个有效点的运动外推位置做门限，"
                         "超过 2 帧则去掉门限全局重捕。默认关闭（保持官方 tracker 行为）")
    ap.add_argument("--motion-prior", action="store_true",
                    help="开启运动先验：正常帧也用运动外推位置做门限，门限半径随最近速度自适应，"
                         "并给离预测点远的候选加惩罚。用于挡掉墙上静止亮斑之类的假 blob")
    ap.add_argument("--direction-gate", action="store_true",
                    help="实验开关：用最近速度方向限制候选的横向偏移，挡掉"
                         "突然横跳的假点（默认关，保持旧行为）")
    ap.add_argument("--select-mode", default="default",
                    choices=["default", "mass", "nearest", "mixed"],
                    help="候选选择方式：default/mass/nearest/mixed（实验）")
    ap.add_argument("--score-override", action="store_true",
                    help="实验开关：门限内低分选中、画面里有明显更高分候选时切换")
    ap.add_argument("--no-static-suppress", action="store_true",
                    help="关闭静止候选抑制（默认开启）。网前场地上不动的球在"
                         "候选池里有活球时会被丢弃；只有静止候选时仍会正常跟踪")
    ap.add_argument("--max-disp", type=float, default=300.0)
    ap.add_argument("--protocol", default="nonoverlap", choices=["nonoverlap", "center", "all"],
                    help="默认 nonoverlap 每帧输出一次。center 和 all 为历史滑窗协议")
    ap.add_argument("--overlay-center-all", action="store_true",
                    help="叠加输出：同一视频上画 center（绿）和 all_best_motion（红），只出一个视频")
    ap.add_argument("--rectify", action="store_true",
                    help="启用轨迹修正（TrackNetV3 InpaintNet 式后处理）")
    ap.add_argument("--rectifier-checkpoint",
                    default="runs/tennis/wasb_rectifier_seq16_base/best.pt")
    ap.add_argument("--rectify-seq-len", type=int, default=0,
                    help="修正窗口长度（0=读取 checkpoint 里的 config）")
    ap.add_argument("--rectify-max-gap", type=int, default=10,
                    help="只修正 <=N 帧的连续空洞")
    ap.add_argument("--compare-fill", action="store_true",
                    help="对照可视化：同一批空洞上同时画线性插值（绿环）和 rectifier"
                         "（品红环）；隐含开启 --rectify")
    ap.add_argument("--compare-csv", default=None,
                    help="对照模式下把 det/interp/rect 三份结果写成 CSV")
    ap.add_argument("--ball-radius", type=int, default=BALL_RADIUS,
                    help=f"检测点绘制半径（默认 {BALL_RADIUS}）")
    ap.add_argument("--compare-dot-radius", type=int, default=8,
                    help="对照模式绿点/品红点半径（默认 8）")
    ap.add_argument("--rectify-y-th", type=float, default=0.05,
                    help="只补球仍在画面内的空洞：Y > h*该比例（TrackNetV3 用 0.05）")
    ap.add_argument("--aggregate", default="best", choices=["best", "average"],
                    help="all 协议的聚合方式：best=选最高分（官方 WASB），average=热图加权平均（TrackNet 式）")
    ap.add_argument("--decode", default="concomp",
                    choices=["concomp", "dark", "softargmax", "argmax"],
                    help="默认 concomp（连通域多候选，历史行为）。DARK 虽然 MDE 略好"
                         "（1.140 vs 1.168，容差的 0.7%%）但 P/F1 略降、朝中心偏置更高，"
                         "两者实测打平，故默认不变；可用 --decode dark 对照")
    ap.add_argument("--dark-blur-kernel", type=int, default=11,
                    help="DARK 热图调制的高斯核（奇数）；本仓 sigma=2.5")
    ap.add_argument("--max-frames", type=int, default=0, help="只处理前 N 帧（0=全部，调试用）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--pred-csv", default=None, help="把最终轨迹写成 CSV（frame,x,y）")
    ap.add_argument("--draw-all-candidates", dest="draw_all_candidates",
                    action="store_true", default=True,
                    help="每帧画出所有 concomp 候选点（青色），红点仍是 tracker 选择；默认开启")
    ap.add_argument("--no-draw-all-candidates", dest="draw_all_candidates",
                    action="store_false",
                    help="关闭 concomp 候选点显示")
    ap.add_argument("--candidates-on-top", action="store_true",
                    help="concomp 候选点最后画（压在红点/补点上面，方便看全部候选）")
    ap.add_argument("--height", type=int, help="默认读取 checkpoint，旧权重默认 288")
    ap.add_argument("--width", type=int, help="默认读取 checkpoint，旧权重默认 512")
    ap.add_argument("--halfpixel", action="store_true",
                    help="为缺少几何元数据的像素中心权重指定对齐方式")
    ap.add_argument("--legacy-x-calibration", action="store_true",
                    help="仅旧 640 权重在 1080p 原图上 x 加 1，新权重禁用")
    args = ap.parse_args()

    # 单卡逐帧推理：PyTorch/OpenCV 默认线程池（100+ 线程）会在小张量预处理
    # 上空转（实测 CPU 2500% 而 GPU 只有 ~10%）。限制成少量线程即可。
    torch.set_num_threads(int(os.environ.get("INFER_TORCH_THREADS", "4")))
    cv2.setNumThreads(0)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)
    if args.threshold is None:
        args.threshold = model.decode_threshold
    global H, W
    meta = model.geometry
    H = args.height if args.height is not None else meta.get("height", 288)
    W = args.width if args.width is not None else meta.get("width", 512)
    model.geometry = dict(width=W, height=H, halfpixel=args.halfpixel or meta.get("halfpixel", False))
    model.legacy_x_calibration = args.legacy_x_calibration
    print(f"geometry={model.geometry} legacy_x_calibration={model.legacy_x_calibration}")
    rectifier = None
    rectifier_seq_len = 16
    if args.rectify or args.compare_fill:
        rectifier, rcfg = load_rectifier(args.rectifier_checkpoint, device)
        rectifier_seq_len = int(args.rectify_seq_len or rcfg.get("seq_len", 16))
        print(f"loaded rectifier {args.rectifier_checkpoint} "
              f"(seq_len={rectifier_seq_len})", flush=True)
    source = Path(args.source)
    out_path = Path(args.output) if args.output else Path("outputs") / f"{source.stem}_viz.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    use_track = not args.no_track
    use_fill = not args.no_fill_gaps
    print(f"weights={args.weights} normalize={args.normalize} track={use_track} "
          f"fill_gaps={use_fill} pred_gate={args.pred_gate} "
          f"motion_prior={args.motion_prior} direction_gate={args.direction_gate} "
          f"static_suppress={not args.no_static_suppress} "
          f"decode={args.decode} device={device} protocol={args.protocol}")
    if args.overlay_center_all:
        n = process_video_overlay(
            model, source, out_path, device, normalize=args.normalize,
            threshold=args.threshold, use_track=use_track,
            max_disp=args.max_disp, max_frames=args.max_frames,
            decode_mode=args.decode, dark_blur_kernel=args.dark_blur_kernel,
            fill_gaps=use_fill, pred_gate=args.pred_gate,
            pred_csv=args.pred_csv, rectifier=rectifier,
            rectifier_seq_len=rectifier_seq_len,
            rectify_max_gap=args.rectify_max_gap,
            rectify_y_th=args.rectify_y_th)
        print(f"done. {n} frames -> {out_path} (center=green, all_best_motion=red)")
        return

    n = process_video(model, source, out_path, device, normalize=args.normalize,
                      threshold=args.threshold, use_track=use_track,
                      max_disp=args.max_disp, max_frames=args.max_frames,
                      protocol=args.protocol, aggregate=args.aggregate,
                      consensus_radius=args.consensus_radius,
                      decode_mode=args.decode, dark_blur_kernel=args.dark_blur_kernel,
                      fill_gaps=use_fill, pred_gate=args.pred_gate,
                      motion_prior=args.motion_prior,
                      direction_gate=args.direction_gate,
                      select_mode=args.select_mode,
                      score_override=args.score_override,
                      static_suppress=not args.no_static_suppress,
                      draw_all_candidates=args.draw_all_candidates,
                      pred_csv=args.pred_csv,
                      rectifier=rectifier,
                      rectifier_seq_len=rectifier_seq_len,
                      rectify_max_gap=args.rectify_max_gap,
                      rectify_y_th=args.rectify_y_th,
                      compare_fill=args.compare_fill,
                      compare_csv=args.compare_csv,
                      candidates_on_top=args.candidates_on_top,
                      ball_radius=args.ball_radius,
                      compare_dot_radius=args.compare_dot_radius)
    print(f"done. {n} frames -> {out_path}")


if __name__ == "__main__":
    main()
