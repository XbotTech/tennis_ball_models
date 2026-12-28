"""推理后端：load + predict → Detection，统一 yolo(框) 与 heatmap(点) 两种后端。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import List, Optional, Sequence

import cv2
import numpy as np
import torch

from ball_detect.letterbox import apply_letterbox, build_letterbox_transform
from ball_detect.models import build_model
from ball_detect.models.postprocessors import SimCCDecoder, SoftArgmaxDecoder, apply_nms
from ball_detect.structures import Detection


class Predictor(ABC):
    """推理后端接口：加载权重 + 单图推理。"""

    @classmethod
    @abstractmethod
    def load(cls, path: str, **kwargs) -> "Predictor":
        """加载权重并返回实例。"""

    @abstractmethod
    def predict(self, image, **kwargs) -> List[Detection]:
        """对单张 BGR 图推理，返回 list[Detection]。"""


class YOLOPredictor(Predictor):
    """基于框的后端（Ultralytics YOLO）。"""

    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path: str, **kwargs) -> "YOLOPredictor":
        from ultralytics import YOLO
        return cls(YOLO(path))

    def predict(self, image, conf: float = 0.25, imgsz: int = 640, max_det: int = 300,
                device=None, iou_threshold: float = 0.4,
                cls_ids: Optional[Sequence[int]] = None) -> List[Detection]:
        """推理并返回去重后的检测结果（bbox 形式）。"""
        results = self.model(image, conf=conf, imgsz=imgsz, max_det=max_det,
                             verbose=False, device=device)[0]
        dets: List[Detection] = []
        if results.boxes is None:
            return dets

        xyxy = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        clss = results.boxes.cls.cpu().numpy().astype(int)

        if cls_ids is not None:
            allowed = set(int(c) for c in cls_ids)
            mask = np.isin(clss, list(allowed))
            xyxy, confs, clss = xyxy[mask], confs[mask], clss[mask]
            if len(xyxy) == 0:
                return dets

        keep = apply_nms(xyxy, confs, iou_threshold)
        for i in keep:
            dets.append(Detection(
                cls_id=int(clss[i]),
                conf=float(confs[i]),
                bbox=tuple(float(v) for v in xyxy[i]),
            ))
        return dets


class HeatmapPredictor(Predictor):
    """基于热图的后端（TrackNet 式单点检测）。

    ``seq_len`` 为输入帧数：1 表示单帧（in_dim=3），L 表示连续 L 帧
    （in_dim=3L）。seq_len>1 时请用 :meth:`predict_frames` 喂入连续帧。
    """

    def __init__(self, model, height: int = 288, width: int = 512,
                 min_conf: float = 0.1, class_id: int = 0, names=None,
                 device=None, seq_len: int = 1):
        self.model = model
        self.height = height
        self.width = width
        self.min_conf = min_conf
        self.class_id = class_id
        self.names = names if names is not None else {0: "ball"}
        self.device = device
        self.seq_len = seq_len
        self._decoder = SoftArgmaxDecoder(min_conf=0.0, cls_id=class_id)
        self.model.eval()

    @classmethod
    def load(cls, path: str, device=None, **kwargs) -> "HeatmapPredictor":
        # RTX 50 系（Blackwell）上 fp32 conv 不走 TF32 路径会极慢，推理前也需开启。
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        ckpt = torch.load(path, map_location=device or "cpu")
        cfg = ckpt.get("model_config", {})
        seq_len = cfg.get("seq_len", 1)
        model = build_model(
            backbone=cfg.get("backbone", "vgg_unet"),
            head=cfg.get("head", "unet_heatmap"),
            in_dim=cfg.get("in_dim", 3 * seq_len),
            out_dim=cfg.get("out_dim", 1),
            base_width=cfg.get("base_width", 64),
        )
        model.load_state_dict(ckpt["model"])
        if device is not None:
            model.to(device)
        return cls(
            model=model,
            height=cfg.get("height", 288),
            width=cfg.get("width", 512),
            min_conf=cfg.get("min_conf", 0.1),
            class_id=cfg.get("class_id", 0),
            names=cfg.get("names", {0: "ball"}),
            device=device,
            seq_len=seq_len,
        )

    def _preprocess(self, image):
        """单张 BGR 图 -> ((3, H, W) 归一化张量, letterbox 变换)。

        变换必须一并返回：解码时要用它做逆映射，不能再用按轴除的旧公式。
        """
        lb = build_letterbox_transform(image.shape[1], image.shape[0],
                                       self.width, self.height)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = apply_letterbox(rgb, lb)
        return torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0, lb

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.device is not None:
            x = x.to(self.device)
        with torch.no_grad():
            return self.model(x)

    def predict(self, image, conf: Optional[float] = None, imgsz=None, max_det=None,
                device=None, cls_ids: Optional[Sequence[int]] = None, **kwargs) -> List[Detection]:
        """对单张 BGR 图推理（仅 ``seq_len==1``）。"""
        if self.seq_len != 1:
            raise ValueError(
                f"seq_len={self.seq_len}>1，请用 predict_frames() 喂入连续 {self.seq_len} 帧")
        thr = self.min_conf if conf is None else conf
        orig_h, orig_w = image.shape[:2]
        x, lb = self._preprocess(image)
        pred = self._forward(x.unsqueeze(0))  # (1, 3, H, W)
        return self._decoder.decode_batch(pred, img_shape=(orig_h, orig_w),
                                          cls_ids=cls_ids, min_conf=thr,
                                          transform=lb)

    def predict_frames(self, frames: Sequence[np.ndarray], conf: Optional[float] = None,
                       cls_ids: Optional[Sequence[int]] = None) -> List[Detection]:
        """对连续 ``seq_len`` 帧推理，输出中间帧（``frames[len//2]``）球点。

        帧按时间顺序排列；坐标按中间帧原图尺寸缩放。
        """
        frames = list(frames)
        if len(frames) != self.seq_len:
            raise ValueError(f"需要 {self.seq_len} 帧，得到 {len(frames)}")
        thr = self.min_conf if conf is None else conf
        center = len(frames) // 2
        orig_h, orig_w = frames[center].shape[:2]
        pre = [self._preprocess(f) for f in frames]  # 各 ((3, H, W), lb)
        x = torch.cat([p[0] for p in pre], dim=0).unsqueeze(0)  # (1, 3L, H, W)
        pred = self._forward(x)
        return self._decoder.decode_batch(pred, img_shape=(orig_h, orig_w),
                                          cls_ids=cls_ids, min_conf=thr,
                                          transform=pre[center][1])


class SimCCPredictor(Predictor):
    """基于 SimCC 的后端（1D x/y 坐标分类，无上采样）。

    ``seq_len`` 为输入帧数；seq_len>1 时请用 :meth:`predict_frames` 喂入连续帧。
    """

    def __init__(self, model, height: int = 288, width: int = 512,
                 min_conf: float = 0.0, class_id: int = 0, names=None,
                 device=None, seq_len: int = 1, split_ratio: float = 2.0):
        self.model = model
        self.height = height
        self.width = width
        self.min_conf = min_conf
        self.class_id = class_id
        self.names = names if names is not None else {0: "ball"}
        self.device = device
        self.seq_len = seq_len
        self.split_ratio = split_ratio
        self._decoder = SimCCDecoder(split_ratio=split_ratio, input_size=(width, height),
                                     min_conf=min_conf, cls_id=class_id)
        self.model.eval()

    @classmethod
    def load(cls, path: str, device=None, **kwargs) -> "SimCCPredictor":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        ckpt = torch.load(path, map_location=device or "cpu")
        cfg = ckpt.get("model_config", {})
        seq_len = cfg.get("seq_len", 1)
        width = cfg.get("width", 512)
        height = cfg.get("height", 288)
        model = build_model(
            backbone=cfg.get("backbone", "vgg_unet"),
            head="simcc",
            in_dim=cfg.get("in_dim", 3 * seq_len),
            out_dim=cfg.get("out_dim", 1),
            base_width=cfg.get("base_width", 64),
            input_size=(width, height),
            simcc_split_ratio=cfg.get("simcc_split_ratio", 2.0),
        )
        model.load_state_dict(ckpt["model"])
        if device is not None:
            model.to(device)
        return cls(
            model=model,
            height=height,
            width=width,
            min_conf=cfg.get("min_conf", 0.0),
            class_id=cfg.get("class_id", 0),
            names=cfg.get("names", {0: "ball"}),
            device=device,
            seq_len=seq_len,
            split_ratio=cfg.get("simcc_split_ratio", 2.0),
        )

    def _preprocess(self, image):
        """单张 BGR 图 -> ((3, H, W) 归一化张量, letterbox 变换)。"""
        lb = build_letterbox_transform(image.shape[1], image.shape[0],
                                       self.width, self.height)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = apply_letterbox(rgb, lb)
        return torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0, lb

    def _forward(self, x: torch.Tensor):
        if self.device is not None:
            x = x.to(self.device)
        with torch.no_grad():
            return self.model(x)

    def predict(self, image, conf: Optional[float] = None, imgsz=None, max_det=None,
                device=None, cls_ids: Optional[Sequence[int]] = None, **kwargs) -> List[Detection]:
        if self.seq_len != 1:
            raise ValueError(
                f"seq_len={self.seq_len}>1，请用 predict_frames() 喂入连续 {self.seq_len} 帧")
        orig_h, orig_w = image.shape[:2]
        x, lb = self._preprocess(image)
        pred_x, pred_y = self._forward(x.unsqueeze(0))
        return self._decoder.decode_batch(
            pred_x.cpu().numpy(), pred_y.cpu().numpy(), img_shape=(orig_h, orig_w),
            transform=lb)

    def predict_frames(self, frames: Sequence[np.ndarray], conf: Optional[float] = None,
                       cls_ids: Optional[Sequence[int]] = None) -> List[Detection]:
        """对连续 ``seq_len`` 帧推理，输出中间帧球点（原图像素坐标）。"""
        frames = list(frames)
        if len(frames) != self.seq_len:
            raise ValueError(f"需要 {self.seq_len} 帧，得到 {len(frames)}")
        center = len(frames) // 2
        orig_h, orig_w = frames[center].shape[:2]
        pre = [self._preprocess(f) for f in frames]  # 各 ((3, H, W), lb)
        x = torch.cat([p[0] for p in pre], dim=0).unsqueeze(0)
        pred_x, pred_y = self._forward(x)
        return self._decoder.decode_batch(
            pred_x.cpu().numpy(), pred_y.cpu().numpy(), img_shape=(orig_h, orig_w),
            transform=pre[center][1])


class SequenceSimCCPredictor:
    """流式 SimCC 后端：逐帧喂入，缓冲区满后输出中间帧球点（含 1 帧滞后）。"""

    def __init__(self, predictor: SimCCPredictor):
        self.predictor = predictor
        self._buf: deque = deque(maxlen=predictor.seq_len)

    @classmethod
    def load(cls, path: str, device=None, **kwargs) -> "SequenceSimCCPredictor":
        return cls(SimCCPredictor.load(path, device=device, **kwargs))

    def stream(self, frame: np.ndarray, conf: Optional[float] = None,
               cls_ids: Optional[Sequence[int]] = None) -> Optional[List[Detection]]:
        self._buf.append(frame)
        if len(self._buf) < self.predictor.seq_len:
            return None
        return self.predictor.predict_frames(list(self._buf), conf=conf, cls_ids=cls_ids)

    def reset(self):
        self._buf.clear()


class SequenceHeatmapPredictor:
    """流式热图后端：逐帧喂入，缓冲区满后输出中间帧球点（含 1 帧滞后）。"""

    def __init__(self, predictor: HeatmapPredictor):
        self.predictor = predictor
        self._buf: deque = deque(maxlen=predictor.seq_len)

    @classmethod
    def load(cls, path: str, device=None, **kwargs) -> "SequenceHeatmapPredictor":
        return cls(HeatmapPredictor.load(path, device=device, **kwargs))

    def stream(self, frame: np.ndarray, conf: Optional[float] = None,
               cls_ids: Optional[Sequence[int]] = None) -> Optional[List[Detection]]:
        """喂入一帧；缓冲不足 ``seq_len`` 时返回 None，否则返回中间帧球点。"""
        self._buf.append(frame)
        if len(self._buf) < self.predictor.seq_len:
            return None
        return self.predictor.predict_frames(list(self._buf), conf=conf, cls_ids=cls_ids)

    def reset(self):
        self._buf.clear()


def load_predictor(path: str, backend: str = "yolo", device=None, **kwargs) -> Predictor:
    """按 backend 加载推理后端（默认 yolo）。"""
    if backend == "heatmap":
        return HeatmapPredictor.load(path, device=device, **kwargs)
    if backend == "simcc":
        return SimCCPredictor.load(path, device=device, **kwargs)
    return YOLOPredictor.load(path)


__all__ = ["Predictor", "YOLOPredictor", "HeatmapPredictor", "SimCCPredictor",
           "SequenceHeatmapPredictor", "SequenceSimCCPredictor", "load_predictor"]
