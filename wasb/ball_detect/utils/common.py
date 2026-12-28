"""
motionblur 公共工具函数
=======================
所有脚本共享的基础函数：mask 处理、alpha 合成、轨迹生成、旋转、可视化等。
"""

import math
import cv2
import numpy as np
from pathlib import Path


# =========================
# 文件 / 路径
# =========================
def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def clear_dir(path):
    """删除目录下所有文件（不递归），目录不存在则跳过。用于清空输出面板。"""
    import glob
    for f in glob.glob(str(Path(path) / "*")):
        try:
            Path(f).unlink()
        except OSError:
            pass


def match_histogram_rgba(
    ball_rgba: np.ndarray,
    ref_bgr: np.ndarray,
    alpha_thresh: int = 20,
    strength: float = 1.0,
) -> np.ndarray:
    """Match a pasted ball's luminance distribution to a reference ball.

    Histogram matching happens only in YCrCb's Y channel, so the pasted ball
    keeps its orange hue and its alpha channel.  Pixels in the feathered edge
    are ignored when estimating the source distribution; otherwise transparent
    black pixels would make the pasted ball unnecessarily dark.
    """
    out = ball_rgba.copy()
    if (
        out.ndim != 3
        or out.shape[2] < 4
        or ref_bgr is None
        or ref_bgr.size == 0
        or not 0.0 < strength <= 1.0
    ):
        return out

    mask = out[:, :, 3] > alpha_thresh
    if int(mask.sum()) < 20:
        return out

    ref = ref_bgr[:, :, :3] if ref_bgr.ndim == 3 and ref_bgr.shape[2] >= 3 else None
    if ref is None or ref.size < 20:
        return out

    ball_ycc = cv2.cvtColor(out[:, :, :3], cv2.COLOR_BGR2YCrCb)
    ref_ycc = cv2.cvtColor(ref, cv2.COLOR_BGR2YCrCb)
    src_y = ball_ycc[:, :, 0][mask]
    ref_y = ref_ycc[:, :, 0].reshape(-1)

    src_hist = np.bincount(src_y, minlength=256)
    ref_hist = np.bincount(ref_y, minlength=256)
    src_cdf = np.cumsum(src_hist, dtype=np.float64) / src_y.size
    ref_cdf = np.cumsum(ref_hist, dtype=np.float64) / ref_y.size

    # For every source brightness quantile, pick the equivalent reference
    # brightness. searchsorted also remains well-defined for flat histograms.
    lut = np.searchsorted(ref_cdf, src_cdf, side="left").clip(0, 255).astype(np.uint8)
    mapped_y = lut[src_y]
    if strength < 1.0:
        mapped_y = np.rint(src_y * (1.0 - strength) + mapped_y * strength).astype(np.uint8)
    ball_ycc[:, :, 0][mask] = mapped_y

    out[:, :, :3][mask] = cv2.cvtColor(ball_ycc, cv2.COLOR_YCrCb2BGR)[mask]
    return out


def list_images(folder):
    """递归收集文件夹中所有常见图像格式"""
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.JPG", "*.JPEG", "*.PNG"]
    paths = []
    for ext in exts:
        paths.extend(Path(folder).glob(ext))
    return sorted(paths)


def parse_frame_idx(path):
    """从文件名提取帧序号（纯数字部分），例如 frame_0042.png -> 42"""
    stem = Path(path).stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if digits == "":
        return None
    return int(digits)


# =========================
# Mask 处理
# =========================
def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """保留 mask 中面积最大的连通域"""
    mask_u8 = (mask.astype(np.uint8)) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask.astype(bool)
    largest_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return labels == largest_idx


def mask_to_bbox(mask: np.ndarray):
    """mask -> [x1, y1, x2, y2] 紧致边界框"""
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def compute_mask_center(mask: np.ndarray):
    """mask 质心 (cx, cy)"""
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def equivalent_diameter(mask: np.ndarray):
    """mask 等效圆直径"""
    area = float(mask.sum())
    if area <= 1e-6:
        return 1.0
    return math.sqrt(4.0 * area / math.pi)


def alpha_mask_from_rgba(rgba: np.ndarray):
    """从 RGBA 图像取 alpha > 0 的二值 mask"""
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return None
    return rgba[:, :, 3] > 0


# =========================
# RGBA 图像处理
# =========================
def crop_rgba_from_bgr_mask(image_bgr: np.ndarray, mask: np.ndarray):
    """
    从 BGR 原图 + 二值 mask 裁剪出 RGBA 前景。
    用于 segment 步骤的输出。
    返回 (rgba, bbox)
    """
    bbox = mask_to_bbox(mask)
    if bbox is None:
        return None, None

    x1, y1, x2, y2 = bbox
    crop_bgr = image_bgr[y1:y2 + 1, x1:x2 + 1].copy()
    crop_mask = mask[y1:y2 + 1, x1:x2 + 1].astype(np.uint8) * 255

    bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = crop_mask
    return bgra, bbox


def resize_rgba_keep_alpha(image_rgba: np.ndarray, scale: float):
    """
    对 RGBA 图像做 premultiplied resize，避免透明区颜色插值污染边缘。
    """
    h, w = image_rgba.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    rgb = image_rgba[:, :, :3].astype(np.float32)
    alpha = image_rgba[:, :, 3:4].astype(np.float32) / 255.0

    rgb_pm = rgb * alpha
    rgb_pm_resized = cv2.resize(rgb_pm, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    alpha_resized = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    if alpha_resized.ndim == 2:
        alpha_resized = alpha_resized[:, :, None]

    rgb_resized = np.where(
        alpha_resized > 1e-6,
        rgb_pm_resized / np.maximum(alpha_resized, 1e-6),
        0.0
    )

    out = np.zeros((new_h, new_w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(rgb_resized, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(alpha_resized[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
    out[out[:, :, 3] == 0, :3] = 0
    return out


def rotate_rgba(image_rgba: np.ndarray, angle_deg: float):
    """
    旋转 RGBA 图像，自动扩边，保留 alpha 通道。
    """
    h, w = image_rgba.shape[:2]
    center = (w / 2.0, h / 2.0)

    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])

    new_w = int(np.ceil(h * sin + w * cos))
    new_h = int(np.ceil(h * cos + w * sin))

    M[0, 2] += (new_w / 2.0) - center[0]
    M[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        image_rgba, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return rotated


# =========================
# Alpha 合成（线性累加，用于轨迹积分）
# =========================
def alpha_blend(dst_rgba: np.ndarray, src_rgba: np.ndarray,
                x: int, y: int, weight: float = 1.0):
    """
    将 src_rgba 以 premultiplied 方式线性累加到 dst_rgba 的 (x, y) 位置。
    dst_rgba: float32, HxWx4（原地修改）
    src_rgba: uint8 或 float32, hxwx4
    """
    H, W = dst_rgba.shape[:2]
    h, w = src_rgba.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(W, x + w)
    y2 = min(H, y + h)
    if x1 >= x2 or y1 >= y2:
        return

    sx1 = x1 - x
    sy1 = y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    patch = src_rgba[sy1:sy2, sx1:sx2].astype(np.float32)
    alpha = (patch[:, :, 3:4] / 255.0) * weight
    rgb = patch[:, :, :3]

    dst_rgba[y1:y2, x1:x2, :3] += rgb * alpha
    dst_rgba[y1:y2, x1:x2, 3:4] += 255.0 * alpha


def alpha_blend_max(dst_cov: np.ndarray, src_rgba: np.ndarray, x: int, y: int):
    """
    把 src_rgba 的 alpha 通道按 elementwise max 写入 dst_cov。
    用于逐像素归一化时记录「球覆盖包络」——每个像素被球覆盖的最大 alpha，
    作为最终的 alpha（实心拖尾）。dst_cov: float32, HxW（原地修改）。
    """
    H, W = dst_cov.shape
    h, w = src_rgba.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(W, x + w)
    y2 = min(H, y + h)
    if x1 >= x2 or y1 >= y2:
        return

    sx1 = x1 - x
    sy1 = y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    src_a = src_rgba[sy1:sy2, sx1:sx2, 3].astype(np.float32)
    np.maximum(dst_cov[y1:y2, x1:x2], src_a, out=dst_cov[y1:y2, x1:x2])


def normalize_soft(acc: np.ndarray, cov: np.ndarray, falloff: float = 1.0):
    """
    逐像素 soft 归一化（原地修改 acc）。
      rgb   = 加权平均 = Σ(rgb·src_a·w) / Σ(src_a·w)
      alpha = cov × (wsum/wmax)^falloff
    - cov = 覆盖包络(0..255)，保留球自身羽化边缘
    - (wsum/wmax)^falloff = 沿运动方向的淡出，1=中心 → 0=端点
    - falloff=0 → 实心包络；falloff 越大 → 边缘淡得越快
    """
    wsum = acc[:, :, 3]
    eps = 1e-6
    valid = wsum > eps
    rgb = np.zeros_like(acc[:, :, :3])
    rgb[valid] = acc[:, :, :3][valid] * (255.0 / wsum[valid, None])
    acc[:, :, :3] = rgb

    if falloff <= 0:
        acc[:, :, 3] = cov
    else:
        wmax = wsum.max()
        fade = np.power(np.clip(wsum / max(wmax, eps), 0.0, 1.0), falloff)
        acc[:, :, 3] = cov * fade
    return acc


# =========================
# 运动 & 曝光曲线
# =========================
def build_profile(steps: int, profile: str = "uniform"):
    """
    生成 [0, 1] 运动/旋转曲线。
    profile: uniform / ease_in / ease_out / ease_in_out
    返回 (t, s)，其中 t 为均匀时间轴，s 为归一化进度。
    """
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)

    if profile == "uniform":
        s = t
    elif profile == "ease_in":
        s = t ** 2
    elif profile == "ease_out":
        s = 1.0 - (1.0 - t) ** 2
    elif profile == "ease_in_out":
        s = 3 * t**2 - 2 * t**3
    else:
        raise ValueError(f"Unknown profile: {profile}")

    return t, s


def build_exposure_weights(steps: int, mode: str = "uniform"):
    """
    生成曝光时间内的采样权重。
    mode: uniform / front_heavy / rear_heavy / middle_heavy
    返回归一化权重数组，shape=(steps,)
    """
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)

    if mode == "uniform":
        w = np.ones_like(t)
    elif mode == "front_heavy":
        w = 1.0 - t
    elif mode == "rear_heavy":
        w = t
    elif mode == "middle_heavy":
        w = np.exp(-((t - 0.5) ** 2) / 0.04)
    else:
        raise ValueError(f"Unknown exposure mode: {mode}")

    w = w / (w.sum() + 1e-8)
    return w


# =========================
# 轨迹 & 旋转采样
# =========================
def build_wavy_trajectory(
    steps: int,
    distance: float,
    angle_deg: float,
    motion_profile: str = "uniform",
    jitter_amplitude: float = 0.0,
    jitter_freq: float = 0.0,
    noise_scale: float = 0.0,
    random_seed=None,
):
    """
    为每一步生成 (dx, dy) 偏移量。
    主方向 angle_deg 推进 distance，叠加垂直正弦抖动和随机噪声。
    轨迹中心对称（以原点为中心，总跨度 = distance）。
    返回 (dx_list, dy_list)，各为 shape=(steps,) 的 np.ndarray。
    """
    rng = np.random.default_rng(random_seed)
    t, s = build_profile(steps, motion_profile)

    theta = math.radians(angle_deg)
    ux, uy = math.cos(theta), math.sin(theta)       # 主方向单位向量
    vx, vy = -uy, ux                                 # 正交方向单位向量

    main_disp = s * distance
    main_disp = main_disp - distance / 2.0            # 中心对称

    if jitter_amplitude > 0 and jitter_freq > 0:
        phase = rng.uniform(0, 2 * math.pi)
        wave = jitter_amplitude * np.sin(2 * math.pi * jitter_freq * t + phase)
    else:
        wave = np.zeros_like(t)

    if noise_scale > 0:
        noise = rng.normal(0, noise_scale, size=steps).astype(np.float32)
        kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
        kernel = kernel / kernel.sum()
        noise = np.convolve(noise, kernel, mode="same")
    else:
        noise = np.zeros_like(t)

    lateral = wave + noise
    dx = main_disp * ux + lateral * vx
    dy = main_disp * uy + lateral * vy
    return dx, dy


def build_rotation_profile(
    steps: int,
    total_rotation_deg: float = 0.0,
    rotation_profile: str = "uniform",
    wobble_amplitude_deg: float = 0.0,
    wobble_freq: float = 0.0,
    random_seed=None,
):
    """
    为每一步生成旋转角度。
    返回 angles: shape=(steps,) 的 np.ndarray。
    """
    rng = np.random.default_rng(random_seed)
    t, r = build_profile(steps, rotation_profile)

    angles = total_rotation_deg * r

    if wobble_amplitude_deg > 0 and wobble_freq > 0:
        phase = rng.uniform(0, 2 * math.pi)
        wobble = wobble_amplitude_deg * np.sin(2 * math.pi * wobble_freq * t + phase)
        angles = angles + wobble

    return angles


# =========================
# 可视化
# =========================
def save_trajectory_vis(dx_list, dy_list, save_path):
    """将轨迹绘制为图片，便于调试"""
    dx = np.array(dx_list)
    dy = np.array(dy_list)

    min_x, max_x = dx.min(), dx.max()
    min_y, max_y = dy.min(), dy.max()

    pad = 20
    W = int(np.ceil(max_x - min_x)) + 2 * pad + 1
    H = int(np.ceil(max_y - min_y)) + 2 * pad + 1

    canvas = np.ones((H, W, 3), dtype=np.uint8) * 255

    pts = []
    for x, y in zip(dx, dy):
        px = int(round(x - min_x + pad))
        py = int(round(y - min_y + pad))
        pts.append((px, py))

    for i in range(1, len(pts)):
        cv2.line(canvas, pts[i - 1], pts[i], (0, 0, 255), 1)

    for p in pts[::max(1, len(pts) // 50)]:
        cv2.circle(canvas, p, 2, (255, 0, 0), -1)

    cv2.imwrite(str(save_path), canvas)


def make_preview(image_bgr, mask, ball_rgba, blur_rgba, target_h=240):
    """
    拼接预览图：原图+mask轮廓 | RGBA cutout | blur 结果
    """
    vis_list = []

    # 原图 + mask 轮廓
    vis0 = image_bgr.copy()
    contours, _ = cv2.findContours(
        (mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(vis0, contours, -1, (0, 0, 255), 2)
    vis_list.append(vis0)

    # cutout 预览（白底）
    bg1 = np.ones((max(200, ball_rgba.shape[0]), max(200, ball_rgba.shape[1]), 3), dtype=np.uint8) * 255
    alpha1 = ball_rgba[:, :, 3:4] / 255.0
    fg1 = ball_rgba[:, :, :3].astype(np.float32)
    bg1[:ball_rgba.shape[0], :ball_rgba.shape[1]] = (
        fg1 * alpha1 + bg1[:ball_rgba.shape[0], :ball_rgba.shape[1]].astype(np.float32) * (1 - alpha1)
    ).astype(np.uint8)
    vis_list.append(bg1)

    # blur 预览（白底）
    bg2 = np.ones((max(240, blur_rgba.shape[0]), max(240, blur_rgba.shape[1]), 3), dtype=np.uint8) * 255
    alpha2 = blur_rgba[:, :, 3:4] / 255.0
    fg2 = blur_rgba[:, :, :3].astype(np.float32)
    bg2[:blur_rgba.shape[0], :blur_rgba.shape[1]] = (
        fg2 * alpha2 + bg2[:blur_rgba.shape[0], :blur_rgba.shape[1]].astype(np.float32) * (1 - alpha2)
    ).astype(np.uint8)
    vis_list.append(bg2)

    # 统一高度拼接
    resized = []
    for v in vis_list:
        h, w = v.shape[:2]
        scale = target_h / h
        resized.append(cv2.resize(v, (int(w * scale), target_h)))

    return np.concatenate(resized, axis=1)
