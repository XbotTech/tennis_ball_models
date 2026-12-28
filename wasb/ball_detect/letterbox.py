"""等比缩放 + 居中填充（letterbox），供数据集 / 推理 / 解码器共用。

热图链路原先直接用 ``cv2.resize(img, (512, 288))`` 做**非等比拉伸**：水平因子
``512/orig_w`` 与垂直因子 ``288/orig_h`` 独立计算。因为 ``512x288`` 本身就是 16:9，
而历史训练集与验证集恰好 100% 是 16:9（1280x720 / 1920x1080），两个因子恒等 ——
那条拉伸分支在有标注的数据上从未被触发过，实际执行的始终是等比缩小。

换成 letterbox 后，对 16:9 输入**逐像素等价**于原来的 ``cv2.resize``（padding 为 0、
scale 相同），因此现有权重与历史 P/R 指标不受影响；非 16:9 输入才产生填充，
球场几何与球的形状不再被压变形。

坐标约定（重要）：本模块的 "model" 指**热图/模型输入空间**（默认 512x288），
"raw" 指**原图像素空间**。参数一律显式写成 ``target_w, target_h``——
仓库里 ``infer_heatmap.py`` 用 ``H, W`` 而 ``models/__init__.py`` 等用 ``(W, H)``，
命名顺序不一致，别再用 ``W, H`` 这种简写。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

# 与 ai_coach_infer 的 letterbox() 默认值及 ultralytics 惯例一致（灰边）
PAD_VALUE = 114

# 与既有管线保持一致。**不要**改成 INTER_AREA —— 那会改变 16:9 输入的结果，
# 破坏「16:9 下 letterbox 与 resize 逐像素等价」这条回归保证。
INTERPOLATION = cv2.INTER_LINEAR


@dataclass(frozen=True)
class LetterboxTransform:
    """一次 letterbox 的几何参数，并提供原图 <-> 热图空间的坐标映射。

    scale 是理想等比缩放率，沿用它计算运动阈值。halfpixel 模式按
    cv2.resize 实际取整后的宽、高分别映射像素中心，padding 在缩放后加入。
    """

    orig_w: int
    orig_h: int
    target_w: int
    target_h: int
    scale: float
    pad_x: int
    pad_y: int
    resized_w: int
    resized_h: int
    halfpixel: bool = False

    @property
    def offset(self) -> float:
        """保留旧接口的名义偏移。实际映射请使用正反变换方法。"""
        return (self.scale - 1) * 0.5 if self.halfpixel else 0.0

    def raw_to_model(self, x: float, y: float) -> Tuple[float, float]:
        """原图像素 -> 热图空间（训练时标注坐标走这里）。"""
        if self.halfpixel:
            return ((x + 0.5) * self.resized_w / self.orig_w - 0.5 + self.pad_x,
                    (y + 0.5) * self.resized_h / self.orig_h - 0.5 + self.pad_y)
        return (x * self.scale + self.pad_x, y * self.scale + self.pad_y)

    def model_to_raw(self, x: float, y: float) -> Tuple[float, float]:
        """热图像素中心 -> 原图像素中心。保留亚像素，不在此处裁剪或取整。"""
        if self.halfpixel:
            return ((x - self.pad_x + 0.5) * self.orig_w / self.resized_w - 0.5,
                    (y - self.pad_y + 0.5) * self.orig_h / self.resized_h - 0.5)
        return ((x - self.pad_x) / self.scale, (y - self.pad_y) / self.scale)


def build_letterbox_transform(orig_w: int, orig_h: int,
                              target_w: int = 512, target_h: int = 288,
                              halfpixel: bool = False) -> LetterboxTransform:
    """按原图尺寸算出 letterbox 几何参数。

    取整方式：缩放后尺寸用 ``round``（对齐 ai_coach_infer 的 ``letterbox()``），
    填充量用 ``//2``（左右/上下对称，避免单侧多 1px）。

    ``halfpixel``：是否修**半像素坐标约定**。

      ``cv2.resize`` 的实际映射是 ``dst = s*src + (0.5s - 0.5)``，而本模块的
      ``raw_to_model`` 原本只写 ``s*src`` —— 两者差一个常数项。**实测确认**
      （2026-10-13，5 个测试点残差 < 0.005px）：

        ==========  ========  ==============  =============
        源分辨率    scale     错位量          反算回原图的误差
        ==========  ========  ==============  =============
        1280x720    0.4000    -0.300px        -0.75px
        1920x1080   0.2667    -0.367px        -1.37px
        ==========  ========  ==============  =============

      即缩放后**球在图像里的实际位置**与**标签声称的位置**差了这么多 ——
      模型被迫学一个"目标不落在球上"的人为位移。

      ``halfpixel=True`` 时把该常数项计入正/反变换，使坐标链与图像对齐。
      **注意**：正变换和反变换必须同时带该项（本函数两边一起改），否则会引入
      一个反向的偏移；且**改完必须重训**，旧权重是按旧约定训的。

      默认 False = 保持既有行为（现有权重与历史指标的可比性依赖它）。
    """
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"非法原图尺寸: {orig_w}x{orig_h}")
    scale = min(target_w / orig_w, target_h / orig_h)
    resized_w = int(round(orig_w * scale))
    resized_h = int(round(orig_h * scale))
    pad_x = (target_w - resized_w) // 2
    pad_y = (target_h - resized_h) // 2
    if min(resized_w, resized_h) < 1:
        raise ValueError(f"缩放尺寸无效: {resized_w}x{resized_h}")
    return LetterboxTransform(
        orig_w=int(orig_w), orig_h=int(orig_h),
        target_w=int(target_w), target_h=int(target_h),
        scale=float(scale),
        pad_x=int(pad_x), pad_y=int(pad_y),
        resized_w=resized_w, resized_h=resized_h,
        halfpixel=bool(halfpixel),
    )


def apply_letterbox(img: np.ndarray, t: LetterboxTransform,
                    pad_value: int = PAD_VALUE) -> np.ndarray:
    """把图缩放到 ``t.resized_w x t.resized_h`` 再居中填充到目标尺寸。

    对 16:9 输入且目标为 16:9 时，``t.resized`` 已等于目标尺寸、填充为 0，
    结果与 ``cv2.resize(img, (target_w, target_h))`` 逐像素相同。
    """
    resized = cv2.resize(img, (t.resized_w, t.resized_h),
                         interpolation=INTERPOLATION)
    pad_right = t.target_w - t.resized_w - t.pad_x
    pad_bottom = t.target_h - t.resized_h - t.pad_y
    if t.pad_x == 0 and t.pad_y == 0 and pad_right == 0 and pad_bottom == 0:
        # 零填充分支：直接返回 resize 结果，保证与旧行为逐像素一致
        return resized
    return cv2.copyMakeBorder(
        resized, t.pad_y, pad_bottom, t.pad_x, pad_right,
        cv2.BORDER_CONSTANT, value=(pad_value,) * 3)


__all__ = ["PAD_VALUE", "INTERPOLATION", "LetterboxTransform",
           "build_letterbox_transform", "apply_letterbox"]
