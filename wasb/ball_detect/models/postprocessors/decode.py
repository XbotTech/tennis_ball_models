"""热图解码原语：soft-argmax 亚像素单点、连通域多点检测。

供评估与视频推理共用，避免每个脚本各写一份解码逻辑。

连通域候选的 ``score`` 只用于**同一帧内排序**，不是校准过的概率。默认用
``peak * sqrt(area)``（面积封顶在 1.5×典型球面积）：

- 真球连通域面积很稳定（288×512 / sigma=2.5 / t=0.5 实测 p10/p50/p90 =
  24/28/31 px），peak 才是主要区分度；
- 旧口径 ``sum(heatmap)``（mass）会把面积当分数：一个弥散的大块即使 peak
  只有 0.6，也能靠面积压过 peak 0.8 的真球；
- 面积开根号可以压掉单像素噪声（area=1 时 support=1，而真球约 5.3），
  同时封顶避免超大 blob 白拿面积分。

三套 val（g8-10 / event / gameset）的"多候选帧 top1 命中率"：
mass 89.4% → 本口径 91.1%（gameset +2.9pp，另两套持平）。
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ball_detect.models.postprocessors.soft_argmax import _soft_argmax


def gaussian_blur(heatmap: np.ndarray, kernel: int = 11) -> np.ndarray:
    """DARK 的「热图调制」：高斯模糊 + 峰值幅度还原。

    逐行对齐 mmpose ``mmpose/codecs/utils/post_processing.py:142`` 的
    ``gaussian_blur``。两个容易漏掉的细节：

    1. **零填充边界**：先把热图贴进全零画布再 blur，最后裁掉边框 —— 不是
       ``cv2.GaussianBlur`` 的默认 ``BORDER_REFLECT``。边界外的零会让靠近画面
       边缘的高斯被压低，这正是 DARK 期望的行为。
    2. **幅度还原**：blur 必然压低峰值，必须乘回 ``origin_max / max(blurred)``，
       否则后面取对数后的导数尺度全错。

    Args:
        kernel: 高斯核大小，须为奇数。应与训练热图的高斯 sigma 匹配
            （mmpose 注释：sigma=3 用 K=17，sigma=2 用 K=11）。
    """
    if kernel % 2 != 1:
        raise ValueError(f"kernel 必须是奇数，得到 {kernel}")
    border = (kernel - 1) // 2
    h, w = heatmap.shape
    origin_max = float(np.max(heatmap))

    dr = np.zeros((h + 2 * border, w + 2 * border), dtype=np.float32)
    dr[border:-border, border:-border] = heatmap.astype(np.float32, copy=True)
    dr = cv2.GaussianBlur(dr, (kernel, kernel), 0)
    out = dr[border:-border, border:-border].astype(np.float32, copy=True)

    cur_max = float(np.max(out))
    if cur_max > 0:
        out *= origin_max / cur_max
    return out


def decode_dark(heatmap: np.ndarray, threshold: float = 0.5,
                blur_kernel_size: int = 11) -> Optional[Tuple[float, float]]:
    """DARK 解码：分布感知的亚像素坐标（Zhang et al., CVPR 2020）。

    逐行对齐 mmpose ``mmpose/codecs/utils/refinement.py`` 的
    ``refine_keypoints_dark``。核心思想：**高斯取对数后是二次曲面**，所以在
    argmax 的邻域内对 ``log(heatmap)`` 求一阶/二阶导、用 Hessian 求逆就能解出
    真实极值的亚像素偏移 —— 这是 argmax 与「线性归一化期望」都做不到的
    "distribution-aware"。它正是对系统性偏置（解码器把点往热图中心拉）的修正。

    与 mmpose 的两个关键一致性：
    - **argmax 在原始热图上取**（confidence 也取原始峰值），调制后的图只用于算导数
    - 边界保护条件 ``1 < x < W-2 and 1 < y < H-2``（差分要用到 ±2），不满足时
      **不退化成任何近似，直接返回 argmax 整数坐标**

    Args:
        blur_kernel_size: 调制用的高斯核（见 :func:`gaussian_blur`）。
    """
    peak = float(np.max(heatmap))
    if peak < threshold:
        return None

    h, w = heatmap.shape
    # argmax 在原始热图上取（与 mmpose 的 get_heatmap_maximum 一致，
    # 也在调制之前），这样 confidence 与阈值语义不受 blur 影响
    idx = int(np.argmax(heatmap))
    y, x = divmod(idx, w)
    x = float(x)
    y = float(y)

    hm = gaussian_blur(heatmap, kernel=blur_kernel_size)
    np.maximum(hm, 1e-10, out=hm)
    np.log(hm, out=hm)

    if 1 < x < w - 2 and 1 < y < h - 2:
        xi, yi = int(x), int(y)
        dx = 0.5 * (hm[yi, xi + 1] - hm[yi, xi - 1])
        dy = 0.5 * (hm[yi + 1, xi] - hm[yi - 1, xi])
        dxx = 0.25 * (hm[yi, xi + 2] - 2 * hm[yi, xi] + hm[yi, xi - 2])
        dxy = 0.25 * (hm[yi + 1, xi + 1] - hm[yi - 1, xi + 1]
                      - hm[yi + 1, xi - 1] + hm[yi - 1, xi - 1])
        dyy = 0.25 * (hm[yi + 2, xi] - 2 * hm[yi, xi] + hm[yi - 2, xi])
        if dxx * dyy - dxy ** 2 != 0:
            hessian = np.array([[dxx, dxy], [dxy, dyy]], dtype=np.float64)
            offset = -np.linalg.inv(hessian) @ np.array([[dx], [dy]],
                                                        dtype=np.float64)
            x += float(offset[0, 0])
            y += float(offset[1, 0])
    return (x, y)


def _gaussian_kernel1d(kernel_size: int, sigma: float,
                       device, dtype) -> torch.Tensor:
    x = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def decode_dark_batch(heatmaps: torch.Tensor, threshold: float = 0.5,
                      blur_kernel_size: int = 11):
    """GPU 批量版 DARK 解码，数学与 :func:`decode_dark` 逐项一致。

    Args:
        heatmaps: ``(N, H, W)`` float32 tensor（已在 GPU 上，sigmoid 之后）。
        threshold: 峰值阈值，低于它 valid=False。
        blur_kernel_size: 与 CPU 版相同的调制核。

    Returns:
        ``xy``: ``(N, 2)`` float32；``valid``: ``(N,)`` bool。

    为什么快：整批热图一次性做可分离高斯卷积、导数图用固定核 conv2d，
    最后只在 argmax 处 gather；相比 CPU 逐帧 cv2 + Python 循环，吞吐高一个量级。
    高斯核 sigma 与 OpenCV ``ksize=11, sigma=0`` 的推导保持一致（=2.0）。
    """
    if heatmaps.dim() != 3:
        raise ValueError(f"heatmaps 应为 (N,H,W)，得到 {tuple(heatmaps.shape)}")
    if blur_kernel_size % 2 != 1:
        # 偶数核无法对称补零：可分离卷积输出会比输入小 1px，后面仍用原始
        # (x, y) 做 gather，峰值落在最后一行/列时会 CUDA index out of bounds。
        # CPU 版 gaussian_blur 同样要求奇数核，这里显式拦下而不是静默错位。
        raise ValueError(f"blur_kernel_size 必须是奇数，得到 {blur_kernel_size}")
    n, h, w = heatmaps.shape
    hm = heatmaps.float()
    flat = hm.reshape(n, -1)
    peak, idx = flat.max(dim=1)
    y = torch.div(idx, w, rounding_mode="floor")
    x = idx - y * w

    border = (blur_kernel_size - 1) // 2
    sigma = 0.3 * ((blur_kernel_size - 1) * 0.5 - 1) + 0.8
    k = _gaussian_kernel1d(blur_kernel_size, sigma, hm.device, hm.dtype)
    v = hm.unsqueeze(1)
    # 与 gaussian_blur 一致：先贴零边再用 11x11 可分离卷积，最后裁掉边框
    v = F.pad(v, (border, border, 0, 0))
    v = F.conv2d(v, k.view(1, 1, 1, -1))
    v = F.pad(v, (0, 0, border, border))
    v = F.conv2d(v, k.view(1, 1, -1, 1))
    blur = v[:, 0]

    cur_max = blur.reshape(n, -1).max(dim=1).values
    scale = torch.where(cur_max > 0, peak / cur_max, torch.ones_like(peak))
    loghm = torch.log(torch.clamp(blur * scale[:, None, None], min=1e-10))

    def _conv(kernel: torch.Tensor, padding) -> torch.Tensor:
        kernel = kernel.to(device=hm.device, dtype=hm.dtype)
        return F.conv2d(loghm.unsqueeze(1), kernel, padding=padding)[:, 0]

    dx = _conv(torch.tensor([[[[-0.5, 0.0, 0.5]]]]), (0, 1))
    dy = _conv(torch.tensor([[[[-0.5], [0.0], [0.5]]]]), (1, 0))
    dxx = _conv(torch.tensor([[[[0.25, 0.0, -0.5, 0.0, 0.25]]]]), (0, 2))
    dyy = _conv(torch.tensor([[[[0.25], [0.0], [-0.5], [0.0], [0.25]]]]), (2, 0))
    dxy = _conv(torch.tensor([[[[0.25, 0.0, -0.25],
                                [0.0, 0.0, 0.0],
                                [-0.25, 0.0, 0.25]]]]), (1, 1))

    ar = torch.arange(n, device=hm.device)

    def _g(m):
        return m[ar, y, x]

    a, b, c = _g(dxx), _g(dxy), _g(dyy)
    gx, gy = _g(dx), _g(dy)
    det = a * c - b * b
    inb = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2) & (det != 0)
    ox = torch.zeros_like(gx)
    oy = torch.zeros_like(gy)
    ox[inb] = (-c[inb] * gx[inb] + b[inb] * gy[inb]) / det[inb]
    oy[inb] = (b[inb] * gx[inb] - a[inb] * gy[inb]) / det[inb]
    xy = torch.stack([x.float() + ox, y.float() + oy], dim=1)
    return xy, peak >= threshold


def decode_argmax(heatmap: np.ndarray, threshold: float = 0.5
                  ) -> Optional[Tuple[float, float]]:
    """纯 argmax（整数坐标），作为对照基线。"""
    if float(np.max(heatmap)) < threshold:
        return None
    idx = int(np.argmax(heatmap))
    h, w = heatmap.shape
    return (float(idx % w), float(idx // w))


def decode_softargmax(heatmap: np.ndarray, threshold: float = 0.5) -> Optional[Tuple[float, float]]:
    """单张热图 -> 球心 (x, y)（热图坐标）。

    峰值低于 ``threshold`` 返回 None（判定无球）。
    """
    x, y, conf = _soft_argmax(heatmap)
    if conf < threshold:
        return None
    return (float(x), float(y))


# 典型真球连通域面积（288×512、sigma=2.5、threshold=0.5 实测中位）。
CONCOMP_AREA_REF = 28.0
SCORE_MODES = ("support", "mass", "peak")


def decode_concomp(heatmap: np.ndarray, threshold: float = 0.5,
                   score_mode: str = "support",
                   area_ref: float = CONCOMP_AREA_REF, *, compact: bool = False) -> List[dict]:
    """连通域多点检测：返回候选列表，按 ``score`` 降序。

    与官方 WASB 的连通域解码一致：先阈值二值化，再对每个连通域做质心（质量加权）。

    Args:
        score_mode: 候选排序口径。
            ``support``（默认）: ``peak * sqrt(min(area, 1.5*area_ref))``；
            ``mass``: 官方旧口径，热图值求和（面积越大分越高）；
            ``peak``: 只取峰值。
        area_ref: 典型球连通域面积，只影响 ``support`` 的封顶；默认值见
            :data:`CONCOMP_AREA_REF`。

    每个 det 同时保留 ``mass/peak/area/mean``，供 tracker 做绝对阈值或诊断。
    绝对阈值应看 ``peak``（0~1）或 ``mass``，不要拿 ``score`` 当概率。
    """
    if score_mode not in SCORE_MODES:
        raise ValueError(f"unknown score_mode: {score_mode}（可选 {SCORE_MODES}）")
    if float(heatmap.max()) <= threshold:
        return []
    area_cap = 1.5 * float(area_ref)
    mask = (heatmap > threshold).astype(np.uint8)
    # Restrict labeling to the active ROI. Keep original pixel coordinates and
    # fall back for multiple components (OpenCV may change label tie order).
    if compact:
        left, top, width, height = cv2.boundingRect(mask)
        roi = mask[top:top + height, left:left + width]
        n_labels, labels = cv2.connectedComponents(roi)
    if not compact or n_labels != 2:
        left = top = 0
        roi = mask
        n_labels, labels = cv2.connectedComponents(mask)
    ys, xs = np.nonzero(roi)
    ids = labels[ys, xs]
    ys += top
    xs += left
    weights = heatmap[ys, xs].astype(np.float64)
    areas = np.bincount(ids, minlength=n_labels)
    masses = np.bincount(ids, weights, minlength=n_labels)
    xsum = np.bincount(ids, xs * weights, minlength=n_labels)
    ysum = np.bincount(ids, ys * weights, minlength=n_labels)
    peaks = np.zeros(n_labels)
    np.maximum.at(peaks, ids, weights)
    dets: List[dict] = []
    for m in range(1, n_labels):
        total = float(masses[m])
        if total <= 0.0:
            continue
        peak = float(peaks[m])
        area = int(areas[m])
        x = float(xsum[m] / total)
        y = float(ysum[m] / total)
        if score_mode == "mass":
            score = total
        elif score_mode == "peak":
            score = peak
        else:
            score = peak * math.sqrt(min(float(area), area_cap))
        dets.append({"xy": (x, y), "score": float(score),
                     "mass": total, "peak": peak, "area": area,
                     "mean": total / area})
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets


POINT_MODES = ("dark", "softargmax", "argmax")


def decode_dets(heatmap: np.ndarray, mode: str = "dark", threshold: float = 0.5,
                score_mode: str = "support",
                area_ref: float = CONCOMP_AREA_REF,
                **kwargs) -> List[dict]:
    """解码成候选列表 ``[{"xy": (x, y), "score": conf}, ...]``（按 score 降序）。

    点解码（dark/softargmax/argmax）最多给 1 个候选、score 取热图峰值；
    ``concomp`` 保留原有的连通域多候选行为，``score_mode``/``area_ref`` 只对它生效。
    这样推理侧（tracker / 选最高分）不必区分两种解码方式。
    """
    if mode == "concomp":
        return decode_concomp(heatmap, threshold, score_mode=score_mode,
                              area_ref=area_ref)
    xy = decode_point(heatmap, mode, threshold, **kwargs)
    if xy is None:
        return []
    conf = float(np.max(heatmap))
    return [{"xy": xy, "score": conf, "peak": conf}]


def decode_point(heatmap: np.ndarray, mode: str = "softargmax",
                 threshold: float = 0.5, **kwargs) -> Optional[Tuple[float, float]]:
    """单点解码的统一入口，按 ``mode`` 分派。

    ``dark`` 是唯一带「分布感知」的一档 —— 它用对数空间曲率修正系统性偏置；
    ``softargmax`` 是仓库既有行为（argmax 定位 + ±5 邻域线性归一化期望）；
    ``argmax`` 只作对照基线。默认仍是 ``softargmax``，保持既有行为可回退。
    """
    if mode == "dark":
        return decode_dark(heatmap, threshold, **kwargs)
    if mode == "softargmax":
        return decode_softargmax(heatmap, threshold)
    if mode == "argmax":
        return decode_argmax(heatmap, threshold)
    raise ValueError(f"unknown point decode mode: {mode}（可选 {POINT_MODES}）")


__all__ = ["decode_softargmax", "decode_concomp", "decode_dark", "decode_argmax",
           "decode_point", "decode_dets", "gaussian_blur", "POINT_MODES",
           "CONCOMP_AREA_REF", "SCORE_MODES"]
