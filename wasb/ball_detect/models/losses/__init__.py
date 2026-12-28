"""损失函数（按类别归拢）。"""

from .coord import (DEFAULT_CAP, DEFAULT_THRESH, CoordLoss, coord_loss,
                    soft_peak_coord)
from .focal import focal_loss
from .motion import DEFAULT_CAP as MOTION_CAP
from .motion import DEFAULT_V_MAX, MotionLoss, motion_loss
from .smooth import DEFAULT_CAP as SMOOTH_CAP
from .smooth import DEFAULT_DELTA as SMOOTH_DELTA
from .smooth import SmoothLoss, smooth_loss
from .recall import tversky_loss
from .consistency import ConsistencyLoss, consistency_loss
from .simcc import simcc_loss
from .wbce import WBCELoss, wbce_loss, wbce_neg_weighted


def build_loss(name: str = "wbce", **kwargs):
    """按名称构造损失函数，返回 ``fn(y_pred, y, ...) -> scalar``。"""
    if name in ("wbce", "wbce_loss"):
        return wbce_loss
    if name in ("focal", "focal_loss"):
        gamma = kwargs.pop("gamma", 2.0)
        alpha = kwargs.pop("alpha", None)

        def _focal(y_pred, y, reduce=True):
            return focal_loss(y_pred, y, gamma=gamma, alpha=alpha, reduce=reduce)

        return _focal
    if name in ("simcc", "simcc_loss"):
        return simcc_loss
    raise ValueError(f"Unsupported loss: {name!r}")


def build_recall_loss(loss_cfg: dict):
    """从 config 的 ``loss.recall`` 段构造召回导向辅助损失（Tversky）；未启用返回 None。

    config 形态::

        loss:
          name: wbce
          recall:
            enabled: true
            weight: 0.05      # 相对 WBCE 的量级，需实测调
            alpha: 0.3        # FP 权重
            beta: 0.7         # FN 权重（> alpha 即召回导向）
            window: 0         # 0=整图；33=只在球周围 33×33 内算（推荐）
            adaptive: false   # true 时按当步 WBCE/Tversky 损失值自适应缩放
            adaptive_ratio: 1.0  # 目标：加权后 Tversky 损失 = ratio × WBCE
            max_weight: 0.05  # 自适应权重的上限（防 Tversky≈0 时爆炸）
    """
    c = (loss_cfg or {}).get("recall") or {}
    if not c.get("enabled", False):
        return None
    alpha = float(c.get("alpha", 0.3))
    beta = float(c.get("beta", 0.7))
    weight = float(c.get("weight", 0.05))
    window = int(c.get("window", 0))
    adaptive = bool(c.get("adaptive", False))
    adaptive_ratio = float(c.get("adaptive_ratio", 1.0))
    max_weight = float(c.get("max_weight", weight))

    def _fn(y_pred, y, base=None):
        rec = tversky_loss(y_pred, y, alpha=alpha, beta=beta, window=window,
                           batched=bool(c.get("batched", False)))
        if adaptive and base is not None:
            # 让加权后的 Tversky 与 WBCE 量级一致：w * rec ≈ ratio * base。
            # 用 detach 后的损失值做标量缩放，不引入二阶梯度；权重本身截断到
            # max_weight，避免 rec→0 时爆炸。AMP 下先转 fp32，避免 fp16 下溢。
            base32 = base.detach().float()
            rec32 = rec.detach().float()
            w = (adaptive_ratio * base32 / (rec32 + 1e-6)).clamp(max=max_weight)
            return w * rec
        return weight * rec

    return _fn


def build_coord_loss(loss_cfg: dict):
    """从 config 的 ``loss.coord`` 段构造辅助坐标损失；未启用时返回 None。

    config 形态::

        loss:
          name: wbce
          weight: 1.0
          coord:
            enabled: true
            weight: 0.05      # 相对 WBCE 的量级，需实测调
            thresh: 0.7       # 见 coord.py 的实测依据
            mode: l1
    """
    c = (loss_cfg or {}).get("coord") or {}
    if not c.get("enabled", False):
        return None
    return CoordLoss(
        thresh=float(c.get("thresh", DEFAULT_THRESH)),
        mode=str(c.get("mode", "l1")),
        weight=float(c.get("weight", 1.0)),
        cap=float(c.get("cap", DEFAULT_CAP)),
    )


def build_motion_loss(loss_cfg: dict):
    """从 config 的 ``loss.motion`` 段构造轨迹连续性损失；未启用时返回 None。

    只惩罚相邻帧位移**超过 v_max** 的部分（hinge），所以正常飞行、快速球、
    落地/击球的折点都放行，只拦"球瞬移"。物理依据与实测数据见 motion.py。

    config 形态::

        loss:
          name: wbce
          motion:
            enabled: true
            weight: 0.05      # 相对 WBCE 的量级，需实测调
            v_max: 60.0       # px（512x288 模型空间）；真实数据实测最大 56.1
            mode: l1          # l1 对个别极端帧更稳
    """
    c = (loss_cfg or {}).get("motion") or {}
    if not c.get("enabled", False):
        return None
    return MotionLoss(
        v_max=float(c.get("v_max", DEFAULT_V_MAX)),
        thresh=float(c.get("thresh", DEFAULT_THRESH)),
        mode=str(c.get("mode", "l1")),
        weight=float(c.get("weight", 1.0)),
        cap=float(c.get("cap", MOTION_CAP)),
    )


def build_smooth_loss(loss_cfg: dict):
    """从 ``loss.smooth`` 段构造二阶差分平滑损失；未启用返回 None。

    config 形态::

        loss:
          smooth:
            enabled: true
            weight: 0.05
            delta: 20.0       # px，Huber delta / hinge 门限
            mode: huber       # huber / hinge / l2
            cap: 100.0
    """
    c = (loss_cfg or {}).get("smooth") or {}
    if not c.get("enabled", False):
        return None
    return SmoothLoss(
        delta=float(c.get("delta", SMOOTH_DELTA)),
        mode=str(c.get("mode", "huber")),
        weight=float(c.get("weight", 1.0)),
        cap=float(c.get("cap", SMOOTH_CAP)),
        pred_mass=float(c.get("pred_mass", 1.0)),
        pred_peak=float(c.get("pred_peak", 0.9)),
        start_epoch=int(c.get("start_epoch", 0)),
    )


def build_consistency_loss(loss_cfg: dict):
    """从 ``loss.consistency`` 段构造相邻窗口一致性损失；未启用返回 None。

    启用时训练会改为双窗口前向（当前窗口 + 前一窗口），训练耗时约翻倍。
    """
    c = (loss_cfg or {}).get("consistency") or {}
    if not c.get("enabled", False):
        return None
    return ConsistencyLoss(
        weight=float(c.get("weight", 0.1)),
        mode=str(c.get("mode", "mse")),
    )


__all__ = ["wbce_loss", "wbce_neg_weighted", "WBCELoss", "focal_loss",
           "simcc_loss", "build_loss",
           "coord_loss", "CoordLoss", "soft_peak_coord", "build_coord_loss",
           "motion_loss", "MotionLoss", "build_motion_loss", "DEFAULT_V_MAX",
           "smooth_loss", "SmoothLoss", "build_smooth_loss",
           "consistency_loss", "ConsistencyLoss", "build_consistency_loss"]
