"""统一的网球热图球检测模型评估入口。

一个脚本评估任意多个模型（WASB / TrackNetV2 / TrackNetV4 / WASB 微调），
支持多种协议与解码方式，指标复用 :class:`BallMetrics`。

用法（项目根目录）::

    python -m ball_detect.evaluation.heatmap_eval \
        --data data/tennis/val/tracknetv1 --games 8 9 10 \
        --model tracknet2:tmp/weights/tracknet_v2_tennis_official.pt \
        --model tracknet4:tmp/weights/tracknet_v4_tennis_typeB.pt \
        --model wasb:tmp/weights/wasb_tennis_best.pth.tar \
        --model wasb_ft:runs/wasb_512_v4_finetune/best.pt \
        --protocol center --decode softargmax

``--model`` 格式为 ``TYPE:PATH``（可重复），TYPE 取值：
    - ``tracknet2``  TrackNetV2 官方权重（裸 state_dict 或 {"model_state_dict": ...}）
    - ``tracknet4``  TrackNetV4（TypeB）官方权重
    - ``tracknet4_ft`` TrackNetV4 微调权重（{"model": ..., "model_ema": ...}，优先 EMA）
    - ``wasb``       WASB HRNet 官方权重（{"model_state_dict": ...}）
    - ``wasb_ft``    WASB 微调权重（{"model": ...}，去掉 ``hrnet.`` 前缀）

PATH 后可追加 ``@rgb`` / ``@imagenet`` 覆盖该模型的输入归一化（默认取全局 --normalize），
用于在同一次运行里对比归一化约定不同的模型（如 TrackNetV4 用 rgb、WASB 微调用 imagenet）::

    --model tracknet4_ft:runs/tracknetv4_512_finetune/best_f1.pt@rgb \
    --model wasb_ft:runs/tennis/wasb_512_v5_musgd_ema/best_f1.pt@imagenet

WASB 默认 nonoverlap，按有效帧分组，尾窗只计真实帧。历史 ``--protocol`` 选项中，``center`` 只评中间帧（3-in-1-out）；``all`` 评全部 3 个输出帧（3-in-3-out）。
``--decode``：``softargmax`` / ``concomp``（连通域）/ ``track``（online 跟踪）。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from ball_detect.datasets.tracknet import TrackNetDataset
from ball_detect.evaluation.heatmap_metrics import BallMetrics, CandidateMetrics
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.postprocessors.decode import (POINT_MODES,
                                                     decode_concomp,
                                                     decode_dark_batch,
                                                     decode_point,
                                                     decode_softargmax)
from ball_detect.models.postprocessors.tracker import OnlineTracker
from ball_detect.models.tracknet_v4 import TrackNetV2Official, TrackNetV4
from ball_detect.utils.dl import worker_init_single_thread

MODEL_TYPES = ("tracknet2", "tracknet4", "tracknet4_ft", "wasb", "wasb_ft")

# 默认归一化：官方权重及其微调沿用 ImageNet 均值方差；TrackNetV4 官方约定是 /255
DEFAULT_NORMALIZE = {
    "tracknet2": "rgb",
    "tracknet4": "rgb",
    "tracknet4_ft": "rgb",
    "wasb": "imagenet",
    "wasb_ft": "imagenet",
}


def _load_state(path: str):
    return torch.load(path, map_location="cpu", weights_only=False)


# motion prompt 反归一化用的 mean/std：必须与权重训练时那套输入归一化一致
_NORM_MEAN_STD = {
    "rgb": ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}


def build_model(model_type: str, norm: str = "rgb", residual: bool = False):
    if model_type == "tracknet2":
        return TrackNetV2Official(3)
    if model_type == "tracknet4":
        # 官方权重：保留模型里官方那套反归一化常量（(x/255-0.45)/0.225），逐位复现官方
        return TrackNetV4(3, fusion_type="TypeB")
    if model_type == "tracknet4_ft":
        # 本仓微调的权重：跟训练时的 config 走，用同一套归一化反解回 [0,1]
        mean, std = _NORM_MEAN_STD[norm]
        return TrackNetV4(3, fusion_type="TypeB", norm_mean=mean, norm_std=std)
    if model_type in ("wasb", "wasb_ft"):
        # 残差输入必须用训练时的同一套归一化反解回 [0,1]
        mean, std = _NORM_MEAN_STD.get(norm, _NORM_MEAN_STD["imagenet"])
        return HRNet(3, 3, residual_input=residual, norm_mean=mean, norm_std=std)
    raise ValueError(f"unknown model_type: {model_type}（可选 {MODEL_TYPES}）")


def load_model(model_type: str, path: str, device, weights: str = "ema",
               bn_eval: bool = True, norm: str = "rgb"):
    """按类型构建 + 加载模型。

    ``weights``：微调 ckpt 里取哪套权重 —— ``ema``（滑动平均，训练时选模型的口径）
    或 ``model``（当轮真实权重，部署口径）。
    ``bn_eval``：False 时保持 train 模式（BN 用 batch 统计量）。
    ``norm``：模型训练时的输入归一化，只影响 TrackNetV4 的 motion prompt
    （它要据此把输入反解回 [0,1]，见 tracknet_v4.MotionPromptLayer）。

    train 模式是必须的选项而非疏漏：``ModelEMA`` 只平均参数、不跟踪 BN 的
    ``running_mean/var``，所以 EMA 权重配 eval 模式的 running stats 会失配
    （TrackNetV4 上实测 P 0.97 -> 0.82）。训练时的 P/R 全是在 train 模式下算的。
    """
    d = _load_state(path)
    if model_type in ("tracknet4_ft", "wasb_ft"):
        if weights == "ema":
            raw = d.get("model_ema") or d.get("model")
        else:
            raw = d.get("model")
        if raw is None:
            raise KeyError(f"checkpoint {path} 取不到 weights={weights}（keys={list(d.keys())}）")
        sd = raw
        if model_type == "wasb_ft":
            sd = {k.replace("hrnet.", ""): v for k, v in sd.items()}
    else:
        sd = d.get("model_state_dict", d)
    if model_type in ("wasb", "wasb_ft"):
        from ball_detect.models.wasb_checkpoint import from_state
        mean, std = _NORM_MEAN_STD[norm]
        model = from_state(sd, norm_mean=mean, norm_std=std)
    else:
        model = build_model(model_type, norm=norm)
        model.load_state_dict(sd)
    model = model.to(device)
    return model.eval() if bn_eval else model.train()


class OnnxHeatmapModel(torch.nn.Module):
    """把导出的 ONNX（QDQ/int8 或 fp32）包成 ``model(x) -> logits``，供 evaluate 直接用。

    ONNX 图输出 logits（不带 sigmoid），输入是已归一化的 float32，所以走 CPU、
    关闭 amp、``already_sigmoid=False``。用它可以在同一套 P/R/F1/MDE 协议下
    对比「PyTorch fake-quant」和「导出后的 QDQ 图」。
    """

    def __init__(self, path: str, use_gpu: bool = True):
        super().__init__()
        import onnxruntime as ort
        # onnxruntime-gpu 的 CUDA/cuDNN 库不在默认搜索路径里；preload_dlls()
        # 会从 torch 的 nvidia-* 包里把它们预加载进来（免去手动设 LD_LIBRARY_PATH）
        if use_gpu and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        avail = ort.get_available_providers()
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if use_gpu and "CUDAExecutionProvider" in avail
                     else ["CPUExecutionProvider"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, sess_options=so, providers=providers)
        self.provider = self.sess.get_providers()[0]
        self.input_name = self.sess.get_inputs()[0].name

    def forward(self, x):
        import numpy as np
        arr = x.detach().cpu().numpy()
        # 导出的图是静态 batch=1（端侧口径），这里逐张跑再拼回一个 batch
        outs = [self.sess.run(None, {self.input_name: arr[i:i + 1]})[0]
                for i in range(arr.shape[0])]
        return torch.from_numpy(np.concatenate(outs, axis=0))


class RknnHeatmapModel(torch.nn.Module):
    """在 rknn-toolkit2 的 x86 模拟器里构建 int8 模型并前向。

    两条路径用同一个入口：
      * ``calib=None``  → ``do_quantization=False``，复用 ONNX 里 QDQ 的量化参数（QAT）
      * ``calib=xxx.txt`` → ``do_quantization=True``，RKNN 自己校准（PTQ）

    注意：模拟器只支持 ``load_onnx + build``，不支持 ``load_rknn``（那个只能上板）。
    """

    def __init__(self, onnx_path: str, calib: str | None = None,
                 target: str = "rk3566", opt_level: int = 2):
        super().__init__()
        import onnx
        from rknn.api import RKNN

        m = onnx.load(onnx_path)
        dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
        n_ch = dims[1] if len(dims) > 1 and dims[1] > 0 else 9

        self.rknn = RKNN(verbose=False)
        self.rknn.config(target_platform=target,
                         mean_values=[[0.0] * n_ch], std_values=[[1.0] * n_ch],
                         quantized_dtype="asymmetric_quantized-8",
                         quantized_method="channel",
                         optimization_level=opt_level)
        if self.rknn.load_onnx(onnx_path) != 0:
            raise SystemExit("rknn load_onnx failed")
        if calib:
            ret = self.rknn.build(do_quantization=True, dataset=calib)
        else:
            ret = self.rknn.build(do_quantization=False)
        if ret != 0:
            raise SystemExit("rknn build failed")
        if self.rknn.init_runtime() != 0:
            raise SystemExit("rknn init_runtime failed")

    def forward(self, x):
        import numpy as np
        arr = x.detach().cpu().numpy()
        outs = [np.asarray(self.rknn.inference(inputs=[arr[i:i + 1]],
                                               data_format="nchw")[0])
                for i in range(arr.shape[0])]
        return torch.from_numpy(np.concatenate(outs, axis=0))


def metric_outputs(maps, n_out):
    """Map time-ordered predictions to M's common window without changing frame IDs."""
    if maps.shape[1] == n_out:
        return maps
    if maps.shape[1] in (5, 7) and n_out == 3:
        center = maps.shape[1] // 2
        return maps[:, center - 1:center + 2]
    raise ValueError(f"Cannot compare {maps.shape[1]} outputs with {n_out} labels")


def run_model(model, x, device, amp: bool = True, already_sigmoid: bool = False):
    """前向得到 logits -> sigmoid -> numpy [B, 3, H, W]。

    ``amp=True``（默认）在 CUDA 上用 **fp16 混合精度**前向。

    **为什么默认开**（2026-10-17）：部署端跑的就是 fp16，离线评测必须同口径，
    否则训练日志里的 P/R 和线上表现不是一回事。副作用有两个，都是想要的：
      1. 评测的分配尺寸和训练（AMP fp16）一致 -> allocator 能复用缓存块，
         不再出现「训练 4.7GB + 评测 2.4GB 叠加成 7.8GB」的高水位；
      2. 评测快一些（每轮约 3~4 分钟的评测能省 1/3）。
    ⚠️ 代价：数值和 2026-10-17 之前的 fp32 历史指标不再严格同口径。
    ``amp=False`` 可回退到 fp32（heatmap_eval 可加开关）。
    """
    # 只改传输方式（pin_memory + non_blocking），计算路径/输入布局保持原样，
    # 保证指标与历史评测逐位可比。
    x = x.to(device, non_blocking=True)
    use_amp = bool(amp) and torch.cuda.is_available() and str(device).startswith("cuda")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                         enabled=use_amp):
        if hasattr(model, "forward_logits"):
            out = model.forward_logits(x)  # TrackNetV4 原始 logits
        else:
            out = model(x)  # WASB / TrackNetV2 原始 logits
    if isinstance(out, dict):
        out = out[0]
    if already_sigmoid:
        return out.detach().float().cpu().numpy()
    return torch.sigmoid(out).detach().float().cpu().numpy()


_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406] * 3).view(9, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225] * 3).view(9, 1, 1)


class EvalDataset(Dataset):
    """把 TrackNetDataset 包装成 DataLoader 可并行加载：3 帧输入 + 逐帧 GT。

    ``normalize`` 控制输入归一化：``rgb`` 保持 /255，``imagenet`` 再减均值除方差
    （与 WasbDataset 训练时一致，需和模型训练配置匹配）。
    """

    def __init__(self, base, normalize: str = "imagenet", with_index: bool = False):
        self.base = base
        self.normalize = normalize
        self.with_index = bool(with_index)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return self.sample(i)

    def sample(self, i, cache=None):
        clip_idx, center = self.base._samples[i]
        clip = self.base._clips[clip_idx]
        x, _, _ = (self.base.get_eval_sample(i) if cache is None else
                   self.base.get_eval_sample(i, cache=cache))
        if self.normalize == "imagenet":
            n_ch = x.shape[0]
            if n_ch == _IMAGENET_MEAN.shape[0]:
                mean, std = _IMAGENET_MEAN, _IMAGENET_STD
            else:
                if n_ch % 3:
                    raise ValueError(f"Expected RGB triplets, got {n_ch} channels")
                mean = _IMAGENET_MEAN[:3].repeat(n_ch // 3, 1, 1)
                std = _IMAGENET_STD[:3].repeat(n_ch // 3, 1, 1)
            x = (x - mean) / std
        if getattr(self.base, "residual_cache", None):
            from ball_detect.datasets.wasb_residual import attach_eval
            x = attach_eval(x, self.base, clip, center)
        # seq_len counts output frames only, excluding extra context.
        n_out = int(getattr(self.base, "seq_len", 3))
        start = int(getattr(self.base, "start", -(n_out // 2)))
        vis3, cx3, cy3, usable3 = [], [], [], []
        usable = clip.get("usable")
        for j in range(n_out):
            vis, cx, cy = clip["labels"][center + start + j]
            vis3.append(vis)
            cx3.append(cx)
            cy3.append(cy)
            usable3.append(bool(usable[center + start + j]) if usable is not None else True)
        out = (x, clip_idx, torch.tensor(vis3), torch.tensor(cx3), torch.tensor(cy3),
               torch.tensor(usable3, dtype=torch.bool))
        return out + (i,) if self.with_index else out


class CachedEvalDataset(EvalDataset):
    """Reuse decoded, letterboxed frames only within a single batch."""
    def __getitems__(self, indices):
        cache = {}
        return [self.sample(i, cache) for i in indices]


def run_model_tensor(model, x, device, amp: bool = True, already_sigmoid: bool = False):
    """与 run_model 相同的前向，但**保留 GPU 上的 float32 热图**，供批量 DARK 解码。

    run_model 会立即 ``.cpu().numpy()``；需要 GPU 批量解码时用这个版本，
    避免把 34000 张热图搬回 CPU 再逐帧解码。
    """
    x = x.to(device, non_blocking=True)
    use_amp = bool(amp) and torch.cuda.is_available() and str(device).startswith("cuda")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                         enabled=use_amp):
        if hasattr(model, "forward_logits"):
            out = model.forward_logits(x)
        else:
            out = model(x)
    if isinstance(out, dict):
        out = out[0]
    if already_sigmoid:
        return out.detach().float()
    return torch.sigmoid(out).detach().float()


def _decode(hm, mode, tracker, threshold, blur_kernel_size=11,
            score_mode="support"):
    """解码一张热图 -> (x, y) 或 None。"""
    if mode in POINT_MODES:
        return decode_point(hm, mode, threshold, blur_kernel_size=blur_kernel_size)
    dets = decode_concomp(hm, threshold, score_mode=score_mode)
    if mode == "concomp":
        return tuple(dets[0]["xy"]) if dets else None
    if mode == "track":
        xy, visi = tracker.update(dets)
        return tuple(xy) if visi else None
    raise ValueError(f"unknown decode mode: {mode}")


def _make_loader(dataset, normalize, batch_size, workers, progress, desc,
                 with_index: bool = False):
    """构造评测 DataLoader —— 整个评测里**唯一**发生「读图 + 预处理」的地方。"""
    # pin_memory：每个 batch 是 B×9×288×512 的 float32（bs=8 时约 42MB），
    # 不 pin 的话 run_model 里的 x.to(device) 是同步 pageable 拷贝，实测占评测
    # 时间的一半以上（bs=8：50 -> 66 samples/s）。
    loader = DataLoader(EvalDataset(dataset, normalize=normalize, with_index=with_index),
                        batch_size=batch_size,
                        shuffle=False, num_workers=workers, drop_last=False,
                        pin_memory=True, worker_init_fn=worker_init_single_thread)
    if progress:
        try:
            from tqdm import tqdm
            loader = tqdm(loader, desc=desc or "eval", unit="batch", ncols=88,
                          mininterval=1.0)
        except ImportError:
            pass
    return loader


def _compute_fly(records, thresh_vis: float, thresh_neg: float, max_gap: int):
    """统一飞点统计（不区分正负样本）。

    预测点 -> 期望位置：
      - GT 有球：期望 = GT，阈值 thresh_vis（默认 10px）；
      - GT 无球：期望 = 前后最近有球帧的线性插值（最多 max_gap 帧），
        阈值 thresh_neg（默认 20px；插值本身有误差，放宽一些）。
    预测点与期望距离超过对应阈值记为飞点；无球帧附近没有 GT 可插值的预测记 unjudged。
    返回 (judged, fly_total, fly_vis, fly_neg, unjudged)。
    """
    best = {}
    for r in records:
        key = (r["clip"], r["frame"])
        cur = best.get(key)
        # protocol=all 时同一帧出现在多个窗口：优先中间输出，其次最高置信度
        if (cur is None or (r["j"] == 1 and cur["j"] != 1)
                or (r["j"] == cur["j"] and r["conf"] > cur["conf"])):
            best[key] = r
    by_clip = defaultdict(list)
    for r in best.values():
        by_clip[r["clip"]].append(r)

    judged = fly = fly_vis = fly_neg = unjudged = 0
    for rs in by_clip.values():
        rs.sort(key=lambda r: r["frame"])
        gt = [r for r in rs if r["gt_vis"] and r["gt"] is not None]
        for r in rs:
            if r["pred"] is None:
                continue
            if r["gt_vis"]:
                ex = r["gt"]
                is_neg = False
            else:
                prev = [g for g in gt if g["frame"] < r["frame"]
                        and r["frame"] - g["frame"] <= max_gap]
                nxt = [g for g in gt if g["frame"] > r["frame"]
                       and g["frame"] - r["frame"] <= max_gap]
                p = prev[-1] if prev else None
                n = nxt[0] if nxt else None
                if p is None and n is None:
                    unjudged += 1
                    continue
                if p is not None and n is not None:
                    t = (r["frame"] - p["frame"]) / (n["frame"] - p["frame"])
                    ex = (p["gt"][0] + t * (n["gt"][0] - p["gt"][0]),
                          p["gt"][1] + t * (n["gt"][1] - p["gt"][1]))
                else:
                    ex = (p or n)["gt"]
                is_neg = True
            judged += 1
            thr = thresh_neg if is_neg else thresh_vis
            if math.hypot(r["pred"][0] - ex[0], r["pred"][1] - ex[1]) > thr:
                fly += 1
                if is_neg:
                    fly_neg += 1
                else:
                    fly_vis += 1
    return judged, fly, fly_vis, fly_neg, unjudged


def evaluate(model, dataset, device, mode: str = "softargmax", protocol: str = "all",
             threshold: float = 0.5, batch_size: int = 8, workers: int = 4,
             normalize: str = "imagenet", blur_kernel_size: int = 11,
             fast_dark: bool = True,
             traj_fly: bool = True, fly_thresh_vis: float = 10.0,
             fly_thresh_neg: float = 20.0, fly_max_gap: int = 10,
             progress: bool = False, desc: str = "",
             static_suppress: bool = True,
             score_mode: str = "support",
             already_sigmoid: bool = False,
             records_out: list | None = None,
             skip_unusable: bool = False, log_every: int = 0,
             batch_indices=None, seen_indices=None, match_candidates: bool = True) -> BallMetrics:
    multi = mode == "concomp" and match_candidates
    m = (CandidateMetrics if multi else BallMetrics)(tolerance=4.0)
    tracker = (OnlineTracker(static_suppress=static_suppress)
               if mode == "track" else None)
    # 评估哪些输出帧：3 帧模型 (0,1,2)，12 帧模型 (0..11)；center 取中间通道
    n_out = int(getattr(dataset, "seq_len", 3))
    frames_js = tuple(range(n_out)) if protocol == "all" else (n_out // 2,)
    frame_start = int(getattr(dataset, "start", -(n_out // 2)))
    prev_clip = None
    # GPU 批量 DARK：数学与 CPU 逐帧版一致（见 decode_dark_batch），只支持 dark
    use_fast = bool(fast_dark) and mode == "dark" and str(device).startswith("cuda")
    # 需要 dataset._samples 才能把输出映射到 clip/frame；没有就退回不做轨迹统计
    use_index = bool(traj_fly) and hasattr(dataset, "_samples")
    if batch_indices is None:
        loader = _make_loader(dataset, normalize, batch_size, workers, progress, desc,
                              with_index=use_index)
    else:
        if not use_index or mode != "concomp" or seen_indices is None:
            raise ValueError("Sharded evaluation requires indexed concomp")
        loader = DataLoader(CachedEvalDataset(dataset, normalize=normalize, with_index=True),
                            batch_sampler=batch_indices, num_workers=workers, pin_memory=True,
                            worker_init_fn=worker_init_single_thread,
                            generator=torch.Generator().manual_seed(0))
    records = []

    def _decode_one(hm, vis, cx, cy):
        pred = _decode(hm, mode, None, threshold,
                       blur_kernel_size=blur_kernel_size,
                       score_mode=score_mode)
        gt_vis = vis >= 1
        return pred, gt_vis, ((cx, cy) if gt_vis else None)

    # DARK 解码是逐帧 CPU 计算（高斯模糊 + 对数 Hessian，约 3.6ms/帧）。
    # 无状态解码（dark/argmax/softargmax/concomp）放到线程池，与**下一批**的
    # GPU 前向重叠；track 解码有跨帧状态，必须按顺序单线程。
    # 需要逐帧记录（traj_fly）时不走线程池：CPU 顺序解码较慢，但 GPU DARK 是默认路径。
    pool = ThreadPoolExecutor(max_workers=8) if (
        tracker is None and not multi and not use_fast and not use_index and not skip_unusable) else None
    pending = []
    try:
        for step, batch in enumerate(loader, 1):
            if log_every and step % log_every == 0:
                print(f"eval batch {step}/{len(loader)}", flush=True)
            if use_index:
                x, clip_idx, vis3, cx3, cy3, usable3, idxs = batch
                if seen_indices is not None:
                    seen_indices.extend(idxs.tolist())
            else:
                x, clip_idx, vis3, cx3, cy3, usable3 = batch
                idxs = None
            if use_fast:
                hm = run_model_tensor(model, x, device,
                                      already_sigmoid=already_sigmoid)  # [B, 3, H, W]
                hm = metric_outputs(hm, n_out)
                b_, t_, h_, w_ = hm.shape
                xy, valid = decode_dark_batch(
                    hm.reshape(b_ * t_, h_, w_), threshold, blur_kernel_size)
                xy = xy.reshape(b_, t_, 2).cpu().numpy()
                valid = valid.reshape(b_, t_).cpu().numpy()
                peaks = hm.reshape(b_ * t_, h_, w_).amax(dim=(1, 2)).cpu().numpy()
                for b in range(b_):
                    ci, center = (dataset._samples[int(idxs[b])]
                                  if use_index else (int(clip_idx[b]), None))
                    for j in frames_js:
                        if skip_unusable and not bool(usable3[b, j]):
                            continue
                        pred = ((float(xy[b, j, 0]), float(xy[b, j, 1]))
                                if valid[b, j] else None)
                        gt_vis = vis3[b, j].item() >= 1
                        gt_center = ((cx3[b, j].item(), cy3[b, j].item())
                                     if gt_vis else None)
                        m.add(pred, pred is not None, gt_center, gt_vis)
                        if use_index:
                            records.append({
                                "clip": ci, "frame": center + frame_start + j, "j": j,
                                "pred": pred, "conf": float(peaks[b * t_ + j]),
                                "gt_vis": bool(gt_vis), "gt": gt_center})
                continue
            hms = run_model(model, x, device,
                            already_sigmoid=already_sigmoid)  # [B, 3, H, W]
            hms = metric_outputs(hms, n_out)
            if pool is None:
                for b in range(x.shape[0]):
                    if tracker is not None and clip_idx[b].item() != prev_clip:
                        tracker.refresh()
                        prev_clip = clip_idx[b].item()
                    ci, center = (dataset._samples[int(idxs[b])]
                                  if use_index else (int(clip_idx[b]), None))
                    for j in frames_js:
                        if skip_unusable and not bool(usable3[b, j]):
                            continue
                        if multi or batch_indices is not None:
                            dets = decode_concomp(hms[b, j], threshold, score_mode=score_mode,
                                                  compact=True)
                            points = tuple(tuple(det["xy"]) for det in dets)
                            pred = points[0] if points else None
                        else:
                            pred = _decode(hms[b, j], mode, tracker, threshold,
                                           blur_kernel_size=blur_kernel_size,
                                           score_mode=score_mode)
                        gt_vis = vis3[b, j].item() >= 1
                        gt_center = (cx3[b, j].item(), cy3[b, j].item()) if gt_vis else None
                        if multi:
                            m.add_candidates(points, gt_center, gt_vis)
                        else:
                            m.add(pred, pred is not None, gt_center, gt_vis)
                        if use_index:
                            records.append({
                                "clip": ci, "frame": center + frame_start + j, "j": j,
                                "pred": pred, "conf": float(hms[b, j].max()),
                                "gt_vis": bool(gt_vis), "gt": gt_center})
                            if multi:
                                records[-1]["candidates"] = points
            else:
                # 先收上一批的结果（此时本批的 GPU 前向已经跑完，上一批的
                # CPU 解码也已与之并行完成），再提交本批的解码任务。
                for fut in pending:
                    pred, gt_vis, gt_center = fut.result()
                    m.add(pred, pred is not None, gt_center, gt_vis)
                pending = [
                    pool.submit(_decode_one, hms[b, j], vis3[b, j].item(),
                                cx3[b, j].item(), cy3[b, j].item())
                    for b in range(x.shape[0]) for j in frames_js
                ]
        for fut in pending:
            pred, gt_vis, gt_center = fut.result()
            m.add(pred, pred is not None, gt_center, gt_vis)
    finally:
        if pool is not None:
            pool.shutdown()
    if use_index and records and batch_indices is None:
        judged, fly, fv, fneg, unj = _compute_fly(
            records, fly_thresh_vis, fly_thresh_neg, fly_max_gap)
        m.fly_judged = judged
        m.fly_total = fly
        m.fly_vis = fv
        m.fly_neg = fneg
        m.fly_unjudged = unj
    if records_out is not None:
        records_out.extend(records)
    return m


def main():
    ap = argparse.ArgumentParser(description="网球热图球检测模型统一评估")
    ap.add_argument("--data", default=None,
                    help="TrackNet 数据集根目录（如 data/tennis/val/tracknetv1）。与 --clips 二选一")
    ap.add_argument("--games", type=int, nargs="+", default=[8, 9, 10], help="测试 game 编号")
    ap.add_argument("--clips", nargs="+", default=None,
                    help="改用一组 clip 目录（或其父目录）当验证集：走 WasbDataset。"
                         "用于 event clip 那种扁平结构（--data/--games 只认 game*/Clip*）。"
                         "注意 WasbDataset 内部已按训练配置归一化，本模式下 evaluate 固定用 "
                         "rgb，避免二次归一化")
    ap.add_argument("--onnx", default=None,
                    help="直接评测导出的 ONNX（QDQ/int8，输出 logits）；"
                         "默认用 CUDAExecutionProvider，--onnx-cpu 可强制 CPU")
    ap.add_argument("--already-sigmoid", action="store_true",
                    help="ONNX/RKNN already returns probabilities, skip the second sigmoid")
    ap.add_argument("--onnx-cpu", action="store_true",
                    help="ONNX 评测强制走 CPU（ORT CUDA 不可用或想避开 GPU 时）")
    ap.add_argument("--rknn", default=None,
                    help="用 rknn-toolkit2 **模拟器**构建该 ONNX 并评测（需在 .venv-rknn 里跑）")
    ap.add_argument("--rknn-calib", default=None,
                    help="PTQ 校准集 dataset.txt；不给则复用 ONNX 里的 QDQ 参数（QAT）")
    ap.add_argument("--rknn-target", default="rk3566")
    ap.add_argument("--rknn-opt-level", type=int, default=2,
                    help="QAT 建议 2；3 会做算子融合，官方提示可能造成漂移")
    ap.add_argument("--model", action="append", default=None,
                    help=f"TYPE:PATH，可重复；TYPE ∈ {MODEL_TYPES}")
    ap.add_argument("--protocol", default=None, choices=["nonoverlap", "center", "all"])
    ap.add_argument("--decode", default=None,
                    choices=["softargmax", "concomp", "track", "dark", "argmax"],
                    help="WASB 权重默认用 concomp 全候选匹配。其他后端默认 dark。dark 为分布感知解码（实测 P/F1/MDE 均优于"
                         "softargmax）；softargmax=仓库早先行为（argmax+±5 邻域线性期望）"
                         "—— 要与 2026-10 之前的历史指标对比时才用；"
                         "argmax=整数基线；concomp/track=连通域")
    ap.add_argument("--dark-blur-kernel", type=int, default=11,
                    help="DARK 热图调制的高斯核（奇数）。应与训练 sigma 匹配，"
                         "mmpose 注释：sigma=3 用 17、sigma=2 用 11；本仓 sigma=2.5")
    ap.add_argument("--top1-only", action="store_true",
                    help="复现历史 concomp 评估，仅匹配排名第一的候选。默认匹配全部超过阈值的连通域")
    ap.add_argument("--score-mode", default="support",
                    choices=["support", "mass", "peak"],
                    help="concomp/track 的候选排序口径：support=peak*sqrt(封顶面积)"
                         "（默认）；mass=旧口径热图求和；peak=只看峰值")
    ap.add_argument("--no-static-suppress", action="store_true",
                    help="关闭 tracker 的静止候选抑制（默认开启，仅 track 模式生效）")
    ap.add_argument("--fast-dark", action=argparse.BooleanOptionalAction, default=True,
                    help="GPU 批量 DARK 解码（默认开；--no-fast-dark 回退 CPU 逐帧）")
    ap.add_argument("--normalize", default=None, choices=["rgb", "imagenet"],
                    help="全局输入归一化：rgb=/255，imagenet=(/255-mean)/std。"
                         "不指定则按模型类型取默认值（TrackNet 系 rgb，WASB 系 imagenet）；"
                         "单个模型可用 TYPE:PATH@NORM 覆盖")
    ap.add_argument("--threshold", type=float, default=0.5, help="热图置信度阈值")
    ap.add_argument("--weights", default="ema", choices=["ema", "model"],
                    help="微调 ckpt 取哪套权重：ema（训练选模型的口径）/ model（部署口径）")
    ap.add_argument("--bn-mode", default="eval", choices=["eval", "train"],
                    help="eval=BN 用 running stats（部署口径）；train=BN 用 batch 统计量"
                         "（训练时算 P/R 的口径，配合 --weights ema 才与历史数字可比）")
    ap.add_argument("--halfpixel", action="store_true",
                    help="坐标映射计入 cv2.resize 的半像素常数项（0.5s-0.5）。"
                         "**必须与模型训练时的设置一致**：旧权重用默认（不加此开关），"
                         "用 letterbox_halfpixel=true 重训的权重才加")
    ap.add_argument("--height", type=int, default=None,
                    help="评测输入高（必须与训练配置一致；640 模型传 360）")
    ap.add_argument("--width", type=int, default=None,
                    help="评测输入宽（必须与训练配置一致；640 模型传 640）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None, help="cuda 或 cpu（默认自动）")
    ap.add_argument("--progress", action="store_true",
                    help="显示 tqdm 进度条（长评测时用，能看到跑到哪了）")
    ap.add_argument("--per-clip-out", default=None,
                    help="把逐 clip 的 P/R/F1 写到该 json（按 recall 升序），用于找低召回样本")
    ap.add_argument("--skip-unusable", action="store_true",
                    help="跳过 Labels.csv 里 usable=0 的帧（未标注帧不计入 P/R/F1）")
    args = ap.parse_args()

    specs = []
    for spec in (args.model or []):
        body, _, norm = spec.partition("@")
        if norm and norm not in ("rgb", "imagenet"):
            raise SystemExit(f"非法归一化后缀：@{norm}（可选 rgb / imagenet）")
        mtype, sep, path = body.partition(":")
        if not sep or mtype not in MODEL_TYPES or not path:
            raise SystemExit(f"非法 --model：{spec}（应为 TYPE:PATH[@NORM]，TYPE ∈ {MODEL_TYPES}）")
        specs.append((mtype, path, norm or args.normalize or DEFAULT_NORMALIZE[mtype]))

    n_backends = int(bool(args.onnx)) + int(bool(args.rknn))
    if n_backends + int(bool(specs)) > 1:
        raise SystemExit("--model / --onnx / --rknn 三者只能选一个")
    if n_backends == 0 and not specs:
        raise SystemExit("必须给 --model TYPE:PATH、--onnx PATH 或 --rknn PATH")

    wasb_only = all(kind in ("wasb", "wasb_ft") for kind, _, _ in specs)
    if args.protocol is None:
        args.protocol = "nonoverlap" if wasb_only else "all"
    if args.protocol == "nonoverlap" and not wasb_only:
        ap.error("Non-overlapping validation requires WASB models")
    if args.decode is None:
        args.decode = "concomp" if wasb_only else "dark"
    if args.top1_only and args.decode != "concomp":
        ap.error("--top1-only requires --decode concomp")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # Use the training grid for newly tagged WASB checkpoints. Older files
    # and graph backends retain their command line overrides and defaults.
    geometries = [(_load_state(path).get("geometry") or {}) if typ == "wasb_ft" else {}
                  for typ, path, _ in specs]
    modes = {bool(g.get("halfpixel", False)) for g in geometries}
    if len(modes) > 1 and not args.halfpixel:
        raise SystemExit("新旧坐标约定混合评测，请分别运行或显式 --halfpixel 指定共同参考")
    args.halfpixel = args.halfpixel or True in modes
    for axis, default in (("width", 512), ("height", 288)):
        if getattr(args, axis) is None:
            sizes = {g[axis] for g in geometries if axis in g}
            if len(sizes) > 1:
                raise SystemExit(f"权重输入尺寸不同，请明确指定 --{axis}")
            setattr(args, axis, next(iter(sizes), default))
    print(f"input={args.width}x{args.height} halfpixel={args.halfpixel}")
    # 两条数据入口：--data/--games 走 TrackNetDataset（game*/Clip* 结构）；
    # --clips 走 WasbDataset（任意 clip 目录）。后者见下面对归一化的说明。
    if args.clips:
        from ball_detect.datasets.wasb import WasbDataset, find_clips
        dataset = WasbDataset(find_clips(args.clips), seq_len=3, height=args.height,
                              width=args.width, halfpixel=args.halfpixel)
        # WasbDataset.get_eval_sample 已经按训练配置减过均值了，这里必须让 EvalDataset
        # 用 rgb（= 不再处理），否则会被减两次均值 —— 指标会莫名其妙地低。
        eval_norm = "rgb"
        src = f"clips={len(args.clips)}"
    else:
        if not args.data:
            raise SystemExit("必须给 --data（TrackNet 根目录+--games）或 --clips（clip 目录）")
        dataset = TrackNetDataset(args.data, games=tuple(args.games), seq_len=3,
                                  height=args.height, width=args.width,
                                  halfpixel=args.halfpixel)
        eval_norm = None    # 用每个模型自己的 norm
        src = f"data={args.data} games={list(args.games)}"
    if len(dataset) == 0:
        raise SystemExit(f"验证集为空：{src}")
    print(f"device={device} protocol={args.protocol} decode={args.decode} "
          f"score={args.score_mode} static_suppress={not args.no_static_suppress} "
          f"threshold={args.threshold} samples={len(dataset)} "
          f"weights={args.weights} bn_mode={args.bn_mode} {src}")

    reference = dataset
    def validation_set(nin, nout):
        if args.protocol != "nonoverlap":
            reference.input_context = {5: 1, 7: 2}.get(nin, 0)
            return reference
        from .wasb_nonoverlap import make_windows
        if nin != nout or nin not in (3, 5, 7):
            raise ValueError(f"Expected symmetric WASB, got {nin} in / {nout} out")
        ds = make_windows(reference, nin)
        print(f"nonoverlap stride={nin} windows={len(ds)} real={ds.real_count} "
              f"pad={len(ds)*nin-ds.real_count}")
        return ds

    # evaluate('all') consumes each output of an already partitioned dataset.
    protocol = "all" if args.protocol == "nonoverlap" else args.protocol
    if args.decode == "concomp":
        print("matching=" + ("top1" if args.top1_only else "all_candidates"))
    if args.onnx:
        # 导出后的 ONNX 走 CPU。它和训练时的 PyTorch fake-quant 是两套实现，
        # 这一行数字用来回答"导出到 QDQ 有没有失真 / int8 实际掉多少"。
        onnx_norm = eval_norm or args.normalize or "imagenet"
        model = OnnxHeatmapModel(args.onnx, use_gpu=not args.onnx_cpu)
        dataset = validation_set(model.sess.get_inputs()[0].shape[1] // 3, model.sess.get_outputs()[0].shape[1])
        print(f"onnx provider={model.provider}", flush=True)
        t0 = time.time()
        mm = evaluate(model, dataset, "cpu", mode=args.decode, already_sigmoid=args.already_sigmoid,
                      protocol=protocol, threshold=args.threshold,
                      workers=args.workers, normalize=onnx_norm,
                      blur_kernel_size=args.dark_blur_kernel, fast_dark=False,
                      progress=args.progress, desc=Path(args.onnx).name,
                      static_suppress=not args.no_static_suppress,
                      score_mode=args.score_mode, match_candidates=not args.top1_only,
                      skip_unusable=args.skip_unusable or args.protocol == "nonoverlap")
        print(f"onnx [norm={onnx_norm}] {mm.summary()} ({time.time()-t0:.1f}s)",
              flush=True)
        return

    if args.rknn:
        # 同一个 ONNX、同一条数据：只改 RKNN 的量化方式
        #   --rknn-calib 给定 → do_quantization=True（PTQ，RKNN 自己校准）
        #   不给             → do_quantization=False（QAT，复用 QDQ 里的参数）
        onnx_norm = eval_norm or args.normalize or "imagenet"
        tag = "PTQ" if args.rknn_calib else "QAT"
        import onnx
        graph = onnx.load(args.rknn).graph
        dataset = validation_set(graph.input[0].type.tensor_type.shape.dim[1].dim_value // 3,
                                 graph.output[0].type.tensor_type.shape.dim[1].dim_value)
        model = RknnHeatmapModel(args.rknn, args.rknn_calib,
                                 target=args.rknn_target,
                                 opt_level=args.rknn_opt_level)
        t0 = time.time()
        mm = evaluate(model, dataset, "cpu", mode=args.decode, already_sigmoid=args.already_sigmoid,
                      protocol=protocol, threshold=args.threshold,
                      workers=args.workers, normalize=onnx_norm,
                      blur_kernel_size=args.dark_blur_kernel, fast_dark=False,
                      progress=args.progress, desc=f"rknn-{tag}",
                      static_suppress=not args.no_static_suppress,
                      score_mode=args.score_mode, match_candidates=not args.top1_only,
                      skip_unusable=args.skip_unusable or args.protocol == "nonoverlap")
        print(f"rknn-{tag} [norm={onnx_norm}] {mm.summary()} "
              f"({time.time()-t0:.1f}s)", flush=True)
        return

    # 一个模型一个 evaluate()，逐个跑。
    # 不做「一趟数据喂多个模型」的合并：实测只快 1.27x（前向 42ms/样本 对 读图 15ms/样本，
    # 前向省不掉），却要等全部跑完才出第一个数、中途崩了整趟白跑。逐个跑每轮都落结果。
    results = []
    for mtype, path, norm in specs:
        model = load_model(mtype, path, device, weights=args.weights,
                           bn_eval=args.bn_mode == "eval", norm=norm)
        dataset = validation_set(getattr(model, "_frames_in", 3), getattr(model, "_frames_out", 3))
        t0 = time.time()
        clip_records = [] if args.per_clip_out else None
        m = evaluate(model, dataset, device, mode=args.decode, protocol=protocol,
                     threshold=args.threshold, workers=args.workers,
                     normalize=eval_norm or norm,
                     blur_kernel_size=args.dark_blur_kernel,
                     fast_dark=args.fast_dark,
                     progress=args.progress, desc=Path(path).name,
                     static_suppress=not args.no_static_suppress,
                     score_mode=args.score_mode, match_candidates=not args.top1_only,
                     skip_unusable=args.skip_unusable or args.protocol == "nonoverlap",
                     records_out=clip_records)
        results.append((f"{mtype}:{path}", m))
        if clip_records is not None:
            per = defaultdict(type(m))
            for r in clip_records:
                clip = dataset._clips[r["clip"]]
                name = Path(clip["frames"][0]).parent.parent.name
                if isinstance(m, CandidateMetrics):
                    per[name].add_candidates(r["candidates"], r["gt"], r["gt_vis"])
                else:
                    per[name].add(r["pred"], r["pred"] is not None, r["gt"], r["gt_vis"])
            ordered = sorted(per.items(), key=lambda kv: kv[1].recall)
            payload = {mtype + ":" + path: {n: cm.summary() for n, cm in ordered}}
            Path(args.per_clip_out).write_text(
                json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            worst = ", ".join(f"{n}={cm.recall:.3f}" for n, cm in ordered[:5])
            print(f"per-clip -> {args.per_clip_out}  worst recall: {worst}", flush=True)
        print(f"{mtype:10s} [norm={norm}] {m.summary()}  ({time.time()-t0:.1f}s)", flush=True)

    print(f"\n{'model':30s} {'acc':>8s} {'prec':>8s} {'rec':>8s} {'f1':>8s} {'mde':>8s}")
    print("-" * 66)
    for name, m in results:
        print(f"{name:30s} {m.accuracy:8.4f} {m.precision:8.4f} {m.recall:8.4f} "
              f"{m.f1:8.4f} {m.mde:8.2f}")


if __name__ == "__main__":
    main()
