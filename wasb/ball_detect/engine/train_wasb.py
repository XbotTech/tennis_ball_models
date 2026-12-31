"""基于 WASB HRNet 预训练权重微调（配置文件驱动）。

所有超参数（模型尺寸、输入通道、rgb/bgr、数据源、数据增强及概率、
优化器、学习率调度等）都从 YAML 配置文件读取，方便做消融实验。

用法（项目根目录）::

    python -m ball_detect.engine.train_wasb --config configs/wasb_finetune.yaml
    python -m ball_detect.engine.train_wasb --config configs/wasb_finetune.yaml --resume runs/xxx/last.pt
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from ball_detect.evaluation.wasb_parallel import parallel_evaluate, synchronized_copy
import math
import os
import random
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

from ball_detect.datasets.tracknet import TrackNetDataset
from ball_detect.datasets.wasb import WasbDataset, find_clips
from ball_detect.engine.musgd import MuSGD
from ball_detect.engine.trainer import Trainer
from ball_detect.evaluation.heatmap_eval import evaluate
from ball_detect.evaluation.heatmap_metrics import merge_metrics
from ball_detect.evaluation import wasb_nonoverlap as nonoverlap
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.postprocessors.consensus import center_metrics
from ball_detect.engine.wasb_difficulty import ensure_table
from ball_detect.models.losses import (build_consistency_loss, build_coord_loss,
                                       build_loss, build_motion_loss,
                                       build_recall_loss, build_smooth_loss,
                                       wbce_neg_weighted)
from ball_detect.utils.dl import worker_init_single_thread

class EpochSamplingSampler(Sampler):
    """按 source 在每个 epoch 随机保留一部分样本，其余 source 全量。

    config::

        data:
          epoch_sampling:
            racketvision: 0.25   # 每个 epoch 只随机抽 25% 的 racketvision 样本

    用途：跳帧/低优先级数据量大时，降低它们每轮的占比，同时保留多样性。
    与 DDP 兼容（同一 epoch 内各 rank 的候选集一致，按 rank 切分）。
    """

    def __init__(self, dataset, fractions, world_size=1, rank=0, seed=0):
        self.fractions = {str(k): float(v) for k, v in (fractions or {}).items()}
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.keep_p = []
        for clip_idx, _center in dataset._samples:
            path = str(dataset._clips[clip_idx]["frames"][0])
            p = 1.0
            for key, frac in self.fractions.items():
                if f"/{key}/" in path:
                    p = frac
                    break
            self.keep_p.append(p)
        self._indices = self._draw(0)

    def _draw(self, epoch):
        rng = random.Random(self.seed * 100003 + epoch)
        idx = [i for i, p in enumerate(self.keep_p) if p >= 1.0 or rng.random() < p]
        rng.shuffle(idx)
        # 截断到 world_size 整数倍：否则各 rank 样本数可能差 1，drop_last=True 下
        # 会有一个 rank 少一个 batch，DDP 下一个 allreduce 死等直到 NCCL 超时。
        n = (len(idx) // self.world_size) * self.world_size
        return idx[:n][self.rank::self.world_size]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self._indices = self._draw(self.epoch)

    def __iter__(self):
        return iter(self._indices)

    def __len__(self):
        return len(self._indices)



class DifficultySamplingSampler(Sampler):
    """按难度分级采样：hard 过采样、common 正常、easy 每 epoch 随机抽样。

    config::

        data:
          difficulty_sampling:
            file: tmp/train_difficulty_v2.json   # tmp/score_train_difficulty.py 产出
            easy_peak: 0.90   # 检测正确且 peak >= easy_peak -> easy
            hard_repeat: 2.0  # hard 每 epoch 采样倍数（可小数，期望倍数）
            easy_keep: 0.2    # easy 每 epoch 随机保留比例

    分级只看漏检（误检不管）：visible=1 且 ok=0 -> hard；visible=1 且 ok=1
    且 peak >= easy_peak -> easy；其余（含负样本）-> common。
    与 DDP 兼容：同一 epoch 各 rank 先构建同一全局列表，再按 rank 切分。
    """
    def __init__(self, dataset, cfg, world_size=1, rank=0, seed=0):
        import json
        self.cfg = dict(cfg or {})
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.hard_repeat = float(self.cfg.get("hard_repeat", 2.0))
        self.easy_keep = float(self.cfg.get("easy_keep", 0.2))
        self.easy_peak = float(self.cfg.get("easy_peak", 0.90))
        path = self.cfg.get("file")
        if not path:
            raise ValueError("difficulty_sampling.file 未设置")
        data = json.loads(Path(path).read_text())
        recs = data["records"]
        meta = data["meta"]
        info = {}
        for r, m in zip(recs, meta):
            info[(str(m[0]), int(m[1]))] = (int(r[1]), int(r[8]), float(r[6]))
        self.classes = []
        missing = 0
        for clip_idx, center in dataset._samples:
            clip = dataset._clips[clip_idx]
            fp = Path(clip["frames"][0])
            cd = fp.parent.parent
            try:
                clip_dir = str(cd.resolve().relative_to(Path.cwd().resolve()))
            except ValueError:
                clip_dir = str(cd)
            t = info.get((clip_dir, int(center)))
            if t is None:
                missing += 1
                self.classes.append("common")
                continue
            vis, ok, peak = t
            if vis == 1 and ok == 0:
                self.classes.append("hard")
            elif vis == 1 and ok == 1 and peak >= self.easy_peak:
                self.classes.append("easy")
            else:
                self.classes.append("common")
        self.missing = missing
        self.epoch = 0
        self._indices = self._draw(0)

    def _draw(self, epoch):
        rng = random.Random(self.seed * 100003 + epoch)
        idx = []
        for i, c in enumerate(self.classes):
            if c == "hard":
                reps = int(self.hard_repeat)
                if rng.random() < (self.hard_repeat - reps):
                    reps += 1
                idx.extend([i] * reps)
            elif c == "easy":
                if rng.random() < self.easy_keep:
                    idx.append(i)
            else:
                idx.append(i)
        rng.shuffle(idx)
        # 同 EpochSamplingSampler：截断到 world_size 整数倍，保证各 rank batch 数一致
        n = (len(idx) // self.world_size) * self.world_size
        return idx[:n][self.rank::self.world_size]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self._indices = self._draw(self.epoch)

    def __iter__(self):
        return iter(self._indices)

    def __len__(self):
        return len(self._indices)


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class WasbWrapper(torch.nn.Module):
    """HRNet（输出 {0: logits}）-> sigmoid 热图张量，适配 Trainer/loss 接口。"""

    def __init__(self, hrnet: torch.nn.Module):
        super().__init__()
        self.hrnet = hrnet
        self.peer = None

    def forward(self, x):
        if self.training and getattr(self.hrnet, "aux_head", None) is not None:
            maps, features = self.hrnet.forward_with_features(x)
            return torch.sigmoid(maps[0]), torch.sigmoid(self.hrnet.aux_head(features[1]))
        if self.training and getattr(self.hrnet,"motion_attention",None) is not None:
            maps, motion = self.hrnet(x,with_motion=True)
            return torch.sigmoid(maps[0]),motion
        main = torch.sigmoid(self.hrnet(x)[0])
        if self.training and self.peer is not None:
            return main, torch.sigmoid(self.peer(x)[0])
        return main


def displacement_weights(distances, min_px, factor, edges_only=False):
    """Return a positive-pixel multiplier, never an entire-frame loss multiplier."""
    fast = distances >= min_px
    if edges_only:
        fast[:, 1:-1] = False
    return (1. + fast.float() * (factor - 1.))[..., None, None]


def matched_context_wbce(pred, target, base_loss, frame_weights=None):
    """Train all real outputs. Validation loss uses only M's three common maps."""
    if pred.ndim != 4 or pred.shape[1] not in (5, 7):
        raise ValueError("Expected five or seven predicted heatmaps")
    middle = pred.shape[1] // 2
    common = pred[:, middle - 1:middle + 2]
    if target.shape == common.shape:
        return base_loss(common, target)
    if pred.shape != target.shape:
        raise ValueError("Expected matched training labels or three evaluation labels")
    valid = target[:, :, 0, 0] >= 0
    per_map = base_loss(pred, target.clamp_min(0), reduce=False)
    if frame_weights is None:
        return (per_map * valid).sum() / valid.sum().clamp_min(1)
    weights = valid * frame_weights.view(1, pred.shape[1])
    return (per_map * weights).sum() / weights.sum().clamp_min(1e-12)


matched_five_wbce = matched_context_wbce  # Backward-compatible Q helper.


def auxiliary_wbce(aux, target, base_loss):
    # A stride-two branch samples centers 0,2,4,... Match with odd pooling.
    pooled = torch.nn.functional.max_pool2d(target, kernel_size=3, stride=2, padding=1)
    if aux.shape != pooled.shape:
        raise ValueError(f"Auxiliary shape {aux.shape} != pooled target {pooled.shape}")
    return base_loss(aux, pooled)


def _build_optimizer(cfg: dict, params):
    name = cfg.get("optimizer", "adamw")
    lr = float(cfg.get("lr", 1e-3))
    wd = float(cfg.get("weight_decay", 1e-4))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "adadelta":
        return torch.optim.Adadelta(params, lr=lr, weight_decay=wd)
    raise ValueError(f"unknown optimizer: {name}")


def _build_musgd(cfg: dict, model):
    """MuSGD：2D 权重矩阵 / 4D 卷积核走 Muon+SGD（use_muon），其余（bias/BN/1D）走纯 SGD。"""
    lr = float(cfg.get("lr", 0.01))
    momentum = float(cfg.get("momentum", 0.9))
    wd = float(cfg.get("weight_decay", 5e-4))
    bn = tuple(v for k, v in torch.nn.__dict__.items() if "Norm" in k)
    g_muon, g_weight, g_bn, g_bias = {}, {}, {}, {}
    for module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            fullname = f"{module_name}.{param_name}" if module_name else param_name
            if param.ndim in {2, 4}:
                g_muon[fullname] = param
            elif "bias" in fullname:
                g_bias[fullname] = param
            elif isinstance(module, bn):
                g_bn[fullname] = param
            else:
                g_weight[fullname] = param
    args = {"lr": lr, "momentum": momentum, "nesterov": True}
    groups = [
        {"params": g_weight.values(), **args, "weight_decay": wd},
        {"params": g_bn.values(), **args, "weight_decay": 0.0},
        {"params": g_bias.values(), **args, "weight_decay": 0.0},
        {"params": g_muon.values(), **args, "weight_decay": wd, "use_muon": True},
    ]
    return MuSGD(groups, muon=0.2, sgd=1.0)


def _build_scheduler(cfg: dict, optimizer, start_epoch: int):
    name = cfg.get("lr_scheduler", "cosine")
    epochs = int(cfg.get("epochs", 50))
    # resume 时 optimizer state 里会带着上一轮的 initial_lr（以及当时的 lr）；
    # 不覆盖的话，scheduler 会按旧的 initial_lr 计算，新配置的 lr 静默失效。
    base_lr = float(cfg.get("lr", 1e-3))
    for group in optimizer.param_groups:
        # last_epoch >= 0（resume）时 PyTorch 强制要求 initial_lr 存在，
        # 所以这里是覆盖而不是删除。
        group["lr"] = base_lr * group.get("lr_scale",1.)
        group["initial_lr"] = group["lr"]
    if name == "cosine":
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, last_epoch=start_epoch - 1)
        if start_epoch > 0:
            # torch 2.8 的 CosineAnnealingLR 是递推实现：构造时只把 last_epoch
            # 推到 start_epoch，lr 仍停在 base_lr。不手动设回闭合解的话，resume
            # 后的第一个 epoch 会用 1e-3 训练（epoch 16 本该是 1.46e-4），之后
            # 才按余弦比例继续 —— 等效于每次 resume 都把 LR 重置到峰值。
            lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * start_epoch / epochs))
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale",1.)
        return sch
    if name == "constant":
        return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    if name == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[10, 20], gamma=0.1, last_epoch=start_epoch - 1)
    raise ValueError(f"unknown lr_scheduler: {name}")


def _abs(path: str) -> str:
    p = Path(path)
    return str(p) if p.is_absolute() else str(_PROJECT_ROOT / p)


def _strip_module_prefix(sd: dict) -> dict:
    """剥掉 DDP 的 "module." 前缀。

    落盘/加载都过一遍：单卡的 checkpoint 可以直接在多卡上续训，多卡的 checkpoint
    也能直接单卡加载。本脚本落盘本来就取 raw_model（无前缀），这里只是兜底。
    """
    return {k[len("module."):] if k.startswith("module.") else k: v
            for k, v in sd.items()}


def _expand_frame_weights(sd: dict, frames_in: int, frames_out: int) -> dict:
    """把 3 帧模型（conv1 9ch / 输出头 3ch）扩成 frames_in / frames_out。

    conv1：9ch 权重放到窗口中心 3 帧（center-1, center, center+1）对应的通道，
           其余通道零初始化 —— 初始前向等价于原 3 帧模型，额外上下文从零学。
    输出头以中心对齐，外侧通道从最近的边缘通道初始化。

    仅用于「旧 3 帧权重 -> 多帧模型」的起手加载；已经是目标形状的直接跳过。
    """
    if frames_in == 3 and frames_out == 3:
        return sd
    for prefix in ("hrnet.", ""):
        ck = prefix + "conv1.weight"
        if ck in sd:
            w = sd[ck]
            if w.shape[1] == 3 * frames_in or (frames_in in (5, 7) and w.shape[1] == 3 * frames_in + 1):
                pass
            elif w.shape[1] == 9 and frames_in > 3:
                new = w.new_zeros(w.shape[0], 3 * frames_in, *w.shape[2:])
                start = 3 * (frames_in // 2 - 1)   # 12 帧: 中心 3 帧 = 通道 15..23
                new[:, start:start + 9] = w
                sd[ck] = new
                print(f"expand {ck}: {tuple(w.shape)} -> {tuple(new.shape)}"
                      f"（9ch 放到中心 3 帧通道 {start}..{start + 8}）")
            else:
                raise SystemExit(
                    f"{ck} 通道数 {w.shape[1]} 无法扩到 {3 * frames_in} 帧输入")
        hk = prefix + "final_layers.0.weight"
        if hk in sd:
            w = sd[hk]
            if w.shape[0] == frames_out:
                pass
            elif w.shape[0] == 3 and frames_out > 3:
                # 输出通道 j 对齐到原 3 帧模型的通道：
                # 中心 3 帧（窗口索引 center-1,center,center+1）-> 原通道 0,1,2；
                # 其余帧用最近的边缘通道，训练时再学。
                center = frames_out // 2
                idx = [min(max(j - (center - 1), 0), 2)
                       for j in range(frames_out)]
                sd[hk] = w[idx].clone()
                bk = prefix + "final_layers.0.bias"
                if bk in sd:
                    sd[bk] = sd[bk][idx].clone()
                print(f"expand {hk}: {tuple(w.shape)} -> {tuple(sd[hk].shape)}"
                      f"（中心 3 帧对齐原通道 0/1/2，索引 {idx}）")
            else:
                raise SystemExit(
                    f"{hk} 输出通道 {w.shape[0]} 无法扩到 {frames_out}")
    return sd


def _save_checkpoint(state, path):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    torch.save(state, tmp)
    tmp.replace(path)


def _eligible_center(summary, train):
    return (summary["tp"] + summary["fn"] + summary["fp1"] > 0
            and summary["precision"] >= float(train.get("center_min_precision", 0.))
            and summary["neg_fp_rate"] <= float(train.get("center_max_neg_fp_rate", 1.)))


def main():
    ap = argparse.ArgumentParser(description="WASB 微调（配置文件驱动）")
    ap.add_argument("--config", required=True, help="YAML 配置文件路径")
    ap.add_argument("--resume", default=None, help="从 checkpoint 断点续训")
    ap.add_argument("--reset-best", action="store_true",
                    help="resume 时丢弃 best_tracking，按当前指标（如 flyRate）重新选 best")
    ap.add_argument("--device", default=None, help="覆盖配置里的 device")
    ap.add_argument("--batch", type=int, default=None,
                    help="覆盖 train.batch（单卡 / 每张卡的 batch）")
    ap.add_argument("--lr", type=float, default=None, help="覆盖 train.lr")
    ap.add_argument("--workers", type=int, default=None, help="覆盖 train.workers（每张卡）")
    ap.add_argument("--channels-last", action="store_true",
                    help="用 channels_last 内存格式（4090 上实测约 1.6x 提速，数值等价）")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    a_cfg = cfg.get("augmentation", {})
    t_cfg = cfg["train"]
    o_cfg = cfg.get("output", {})
    # CLI 覆盖（多卡时 batch 的语义是「每张卡」）
    if args.lr is not None:
        t_cfg["lr"] = args.lr
    if args.workers is not None:
        t_cfg["workers"] = args.workers

    # ---- 多卡 DDP（torchrun 启动时 WORLD_SIZE>1）----
    # 单卡/普通 python 启动完全不变：WORLD_SIZE 缺省为 1。
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world_size > 1
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if distributed:
        # 显式给 device_id，避免 NCCL 报 "No device id is provided"（行为本身一致）。
        # timeout 放宽到 30 分钟：rank0 验证时其他 rank 在 barrier 等待，默认 10 分钟
        # 在 GPU 被其他任务争用时容易误报 allreduce timeout（v5 首轮就因此崩过一次）。
        timeout_min = float(os.environ.get("WASB_DDP_TIMEOUT_MIN", "30"))
        dist.init_process_group(backend="nccl",
                                device_id=torch.device("cuda", local_rank),
                                timeout=timedelta(minutes=timeout_min))
        torch.cuda.set_device(local_rank)

    seed = int(t_cfg.get("seed", 0))
    # 每个 rank 用不同种子：DistributedSampler 只保证样本不重叠，
    # 颜色抖动/翻转等 Python 侧随机也要按 rank 分开。
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    dev = args.device or t_cfg.get("device", "auto")
    device = dev if dev != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if distributed:
        device = f"cuda:{local_rank}"

    # 数据
    train_roots = [_abs(r) for r in d_cfg["trainset"]]
    val_roots = [_abs(r) for r in d_cfg.get("valset", [])]
    train_clips = find_clips(train_roots)
    val_clips = find_clips(val_roots)
    if not train_clips:
        raise SystemExit("[Error] 训练集为空（trainset 未匹配到 clip）")
    if not val_clips:
        raise SystemExit("[Error] 验证集为空（valset 未匹配到 clip）")

    # Datasets enumerate supervised windows. Extra input frames never shift GT.
    frames_in = int(m_cfg.get("frames_in", 3))
    frames_out = int(m_cfg.get("frames_out", 3))

    if frames_in != frames_out and (frames_in, frames_out) not in ((5, 3), (7, 5)):
        raise ValueError("Expected symmetric windows, 5-in/3-out or 7-in/5-out")
    # Matched temporal ablations keep the 5/3 sample IDs and common evaluation channels.
    metric_frames = int(m_cfg.get("metric_frames", frames_out))
    supervise_context = metric_frames != frames_out
    if supervise_context and (frames_in, frames_out, metric_frames) not in ((5, 5, 3), (7, 7, 3), (7, 5, 3)):
        raise ValueError("Unsupported context supervision and metric window")
    input_context = (frames_in - metric_frames) // 2
    split_residual = bool(m_cfg.get("split_residual", False))
    ds_kw = dict(
        seq_len=metric_frames, input_context=input_context,
        height=int(m_cfg.get("height", 288)),
        width=int(m_cfg.get("width", 512)),
        sigma=float(d_cfg.get("sigma", 2.5)),
        # 标签形状：heatmap（高斯软标签，默认）或 binary（二值圆盘硬标签）。
        # binary 时 target_radius 为圆盘半径（像素），缺省沿用 sigma。
        target_type=str(d_cfg.get("target_type", "heatmap")),
        target_radius=float(d_cfg["target_radius"]) if d_cfg.get("target_radius") is not None else None,
        input_mode=m_cfg.get("input_mode", "rgb"),
        normalize=m_cfg.get("normalize", {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}),
        color_jitter=a_cfg.get("color_jitter", {}),
        horizontal_flip_p=float(a_cfg.get("horizontal_flip", {}).get("p", 0.0)),
        # 半像素坐标约定：true 时把 cv2.resize 的常数项 0.5s-0.5 计入正/反变换，
        # 使坐标链与图像真正对齐。改了必须重训（见 letterbox.py 的说明）。
        halfpixel=bool(m_cfg.get("letterbox_halfpixel", False)),
    )
    geometry = {k: ds_kw[k] for k in ("width", "height", "halfpixel")}
    loss_cfg = cfg.get("loss", {})
    boost = loss_cfg.get("motion_positive")
    if boost is not None:
        if ((frames_in, frames_out, metric_frames) != (5, 5, 3)
                or ds_kw["target_type"] != "binary" or loss_cfg.get("distillation")
                or not 0 < float(boost["min_px"]) < math.inf
                or not 1 < float(boost["factor"]) < math.inf
                or not isinstance(boost.get("edges_only", False), bool)):
            raise ValueError("motion_positive requires matched 5/5 binary maps and positive displacement")
    cons_cfg = loss_cfg.get("consistency") or {}
    pair_windows = bool(cons_cfg.get("enabled", False))
    occ_cfg = a_cfg.get("occlusion", {})
    # 遮挡/双窗口只作用于训练集；验证/指标集保持原样
    train_ds = WasbDataset(train_clips, **ds_kw, occlusion=occ_cfg,
                           supervise_context=supervise_context,
                           return_displacements=boost is not None,
                           target_context=(frames_out - metric_frames) // 2,
                           fast_input=bool(t_cfg.get("fast_input", False)),
                           degradation=a_cfg.get("degradation", {}),
                           pair_windows=pair_windows, skip_unusable=True,
                           require_consecutive=d_cfg.get("require_consecutive", False))
    eval_kw = dict(ds_kw, color_jitter={}, horizontal_flip_p=0.)
    val_ds = WasbDataset(val_clips, **eval_kw)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit(f"[Error] 空数据集 train={len(train_ds)} val={len(val_ds)}")

    # 验证 P/R 用：复用 heatmap_eval.evaluate()。
    # 主集和附加集合并选模，同时保留分集指标。
    prf_cfg = d_cfg.get("prf", {})
    eval_threshold = float(prf_cfg.get("threshold", .5))
    protocol = prf_cfg.get("protocol", "all")
    radius = float(prf_cfg.get("consensus_radius", 0.))
    # Explicit historical protocols and their checkpoints remain reproducible.
    compatible = (frames_in == frames_out and frames_out in (3, 5, 7)
                  and metric_frames == 3 and protocol == "all"
                  and prf_cfg.get("decode") == "concomp")
    default_metric = nonoverlap.SELECTION if compatible else "f1"
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        default_metric = (ckpt.get("early_stop") or {}).get("metric", "f1")
    selection = t_cfg.get("selection_metric", default_metric)
    use_full = selection == nonoverlap.SELECTION
    if use_full:
        if not compatible:
            raise ValueError("nonoverlap_r4 requires equal 3/5/7 inputs and outputs, metric_frames=3, all/concomp")
        t_cfg["selection_metric"] = selection
        for key, default in (("nonoverlap_min_precision", .98), ("nonoverlap_max_neg_fp_rate", .10)):
            if not 0 <= float(t_cfg.setdefault(key, default)) <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
    if protocol not in ("all", "center") or selection not in ("center_r4", "f1", nonoverlap.SELECTION):
        raise ValueError("Invalid evaluation protocol or selection metric")
    if radius and (metric_frames != 3 or protocol != "all" or prf_cfg.get("decode") != "concomp" or radius < 0):
        raise ValueError("consensus_radius requires all + concomp + three frames")
    prf_root = _abs(prf_cfg.get("root", "data/tennis/val/tracknetv1"))
    prf_games = tuple(int(g) for g in prf_cfg.get("games", [8, 9, 10]))
    # DARK 解码的调制核必须与训练 σ 匹配（mmpose：σ=2→K=11、σ=3→K=17，即 K≈6σ-1）。
    # 默认 11 保持历史口径（σ=2.5 的全部 run 都用它）；σ 扫描的 config 显式覆盖，
    # 例如 σ=5 → 29。事后用 heatmap_eval 评测时也要传同一个 --dark-blur-kernel。
    dark_kernel = int(prf_cfg.get("dark_blur_kernel", 11))
    if dark_kernel % 2 != 1:
        # DARK 高斯调制核必须为奇数（见 decode_dark_batch），启动时就报错，
        # 避免训练到第一个 eval 才挂掉。
        raise SystemExit(f"prf.dark_blur_kernel 必须是奇数，得到 {dark_kernel}")
    # 评测解码方式：高斯软标签用 dark（峰值邻域 log 热图≈二次曲面，DARK 假设成立）；
    # 二值圆盘硬标签用 concomp（官方 WASB 口径：阈值后取最大连通域的质量加权质心），
    # 不再套用 DARK 的高斯曲率假设。默认 dark 保持历史 run 口径。
    eval_decode = str(prf_cfg.get("decode", "dark")).lower()
    if eval_decode not in ("dark", "softargmax", "argmax", "concomp"):
        raise SystemExit(
            f"prf.decode 不支持 {eval_decode}（可选 dark/softargmax/argmax/concomp）")
    val_tracknet_ds = TrackNetDataset(
        prf_root, games=prf_games, seq_len=metric_frames, input_context=input_context,
        height=int(m_cfg.get("height", 288)), width=int(m_cfg.get("width", 512)),
        halfpixel=bool(m_cfg.get("letterbox_halfpixel", False)))
    norm_mean = m_cfg.get("normalize", {}).get("mean", [0.485, 0.456, 0.406])
    normalize_eval = "rgb" if all(float(v) == 0.0 for v in norm_mean) else "imagenet"

    # ⚠️ 两个 Dataset 的归一化口径不同，别搞混：
    #   TrackNetDataset.get_eval_sample 只做 /255，由 EvalDataset 按 normalize_eval 补归一化；
    #   WasbDataset.get_eval_sample **自己已经归一化过了**，所以必须传 "rgb"（= 不再处理），
    #   否则会被减两次均值。两者 _samples/_clips 结构一致，EvalDataset 可直接包装。
    extra_eval = []
    for e in (prf_cfg.get("extra") or []):
        e_roots = [_abs(r) for r in e["roots"]]
        e_ds = WasbDataset(find_clips(e_roots), **eval_kw)
        if len(e_ds) == 0:
            raise SystemExit(f"[Error] prf.extra '{e.get('name')}' 没匹配到样本: {e_roots}")
        extra_eval.append((str(e.get("name", "extra")), e_ds, "rgb"))

    eval_sets = [("main", val_tracknet_ds, normalize_eval), *extra_eval]
    attention = m_cfg.get("motion_attention","")
    if attention:
        if (not use_full or not supervise_context or loss_cfg.get("name")!="wbce"
                or boost or loss_cfg.get("distillation") or pair_windows or (cfg.get("quant") or {}).get("enable")
                or t_cfg.get("optimizer")!="adamw" or t_cfg.get("mixup_alpha",0)):
            raise ValueError("Use the U 5/5 attention recipe")
        if attention=="raw":
            for ds in (train_ds,val_ds,*(d for _,d,_ in eval_sets)):
                ds.residual_cache = _abs(d_cfg["residual_cache"])
    full_sets = {}
    if use_full:
        seen_paths = set()
        for name, ds, _ in eval_sets:
            if name in full_sets:
                raise ValueError(f"Duplicate validation split: {name}")
            full_sets[name] = nonoverlap.make_windows(ds, frames_out, seen_paths)

    batch = int(args.batch if args.batch is not None else t_cfg.get("batch", 8))
    # 验证 batch：forward-only + no_grad，显存远低于训练，可以把同一张卡上的
    # batch 放大，减少 DataLoader / 解码的 per-batch 开销。默认 8 保持历史口径。
    eval_batch = int(t_cfg.get("eval_batch", 8))
    # GPU 批量 DARK 解码（默认开；数学与 CPU 版一致，counts/F1 完全一致，
    # MDE 仅有 1e-4 量级的 fp32 舍入差异）。CPU 设备会自动回退到逐帧解码。
    # GPU 批量 DARK 只在 dark 解码下可用；其他解码走 CPU 逐帧路径。
    eval_fast_dark = bool(t_cfg.get("eval_fast_dark", True)) and eval_decode == "dark"
    # 统一飞点率（不区分正负样本）：
    #   有球帧 dist(pred, GT) > fly_thresh_vis；无球帧 dist(pred, 插值轨迹) > fly_thresh_neg
    fly_thresh_vis = float(t_cfg.get("fly_thresh_vis", 10.0))
    fly_thresh_neg = float(t_cfg.get("fly_thresh_neg", 20.0))
    fly_max_gap = int(t_cfg.get("fly_max_gap", 10))
    workers = int(t_cfg.get("workers", 4))
    # worker_init_fn：把每个 worker 的 OpenCV 线程数压到 1。OpenCV 本机默认 24 线程，
    # 8 个 worker 各开 24 个 = 192 个线程抢 12 个核，反而比单线程慢（实测 1.38x）。
    # 详见 ball_detect/utils/dl.py。
    # persistent_workers：Windows 的 spawn 下，不设的话每个 epoch 结束都会把 worker
    # 全杀掉、下一轮重新 fork（重新 import torch），20 轮白扔几分钟。
    # prefetch_factor：每个 worker 预取多少个 batch（PyTorch 默认 2）。
    # 缓冲总量 = workers × prefetch_factor 个 batch，每个 batch 是
    # batch×9×288×512×4 字节（batch=8 时约 42 MB），而且 pin_memory=True 时是**锁页内存**。
    # workers=12、prefetch=4 → 48 个 batch ≈ 2 GB 锁页内存 —— 32GB 机器扛得住，
    # 但别再往上加了。num_workers=0 时 PyTorch 不接受这个参数，要传 None。
    prefetch = int(t_cfg.get("prefetch_factor", 2))
    _pf = prefetch if workers > 0 else None
    # DDP：DistributedSampler 把样本切成 world_size 份（不重叠），每个 epoch 开始前
    # 由 Trainer 调 set_epoch 重新洗牌；单卡时 sampler=None、行为完全不变。
    # data.epoch_sampling 启用时改用 EpochSamplingSampler（每个 epoch 重抽低优先级 source）。
    epoch_sampling = d_cfg.get("epoch_sampling") or {}
    diff_sampling = d_cfg.get("difficulty_sampling") or {}
    if diff_sampling:
        if diff_sampling.get("refresh_on_mismatch"):
            ensure_table(train_ds, cfg, device, rank, world_size, resume=bool(args.resume))
        train_sampler = DifficultySamplingSampler(train_ds, diff_sampling,
                                                  world_size=world_size, rank=rank,
                                                  seed=int(t_cfg.get("seed", 0)))
        from collections import Counter
        if diff_sampling.get("refresh_on_mismatch") and train_sampler.missing:
            raise ValueError("incomplete difficulty mapping")
        cnt = dict(Counter(train_sampler.classes))
        print(f"difficulty_sampling={diff_sampling} classes={cnt} "
              f"missing={train_sampler.missing} "
              f"epoch0_samples/rank={len(train_sampler)}")
    elif epoch_sampling:
        train_sampler = EpochSamplingSampler(train_ds, epoch_sampling,
                                             world_size=world_size, rank=rank,
                                             seed=int(t_cfg.get("seed", 0)))
        print(f"epoch_sampling={epoch_sampling} "
              f"epoch0_samples/rank={len(train_sampler)}")
    else:
        train_sampler = (DistributedSampler(train_ds, num_replicas=world_size, rank=rank,
                                            shuffle=True, drop_last=True)
                         if distributed else None)
    loader_rng = torch.Generator()
    train_loader = DataLoader(train_ds, batch_size=batch, generator=loader_rng,
                              shuffle=train_sampler is None, sampler=train_sampler,
                              num_workers=workers, drop_last=True, pin_memory=True,
                              persistent_workers=False,  # seed workers by absolute epoch, including resume
                              prefetch_factor=_pf,
                              worker_init_fn=worker_init_single_thread)
    # Only the diagnostic raw validation loss uses this loader. EMA evaluation has its own sharding.
    val_loader = None
    if rank == 0:
        val_loader = DataLoader(val_ds, batch_size=eval_batch, shuffle=False,
                                num_workers=workers, pin_memory=True,
                                persistent_workers=workers > 0,
                                prefetch_factor=_pf,
                                worker_init_fn=worker_init_single_thread)

    # 模型 + 优化器
    norm_cfg = m_cfg.get("normalize") or {}
    branch = m_cfg.get("feature_branch", "")
    aux_weight = float(loss_cfg.get("multiscale_weight", 0))
    if not 0 <= aux_weight < math.inf:
        raise ValueError("Invalid auxiliary weight")
    if aux_weight and (loss_cfg.get("name") != "wbce" or (cfg.get("quant") or {}).get("enable") or
                       any((loss_cfg.get(k) or {}).get("enabled") for k in
                           ("consistency", "suppression", "static_neg_weight"))):
        raise ValueError("Auxiliary supervision requires standard WBCE")
    model = WasbWrapper(HRNet(
        feature_branch=branch, auxiliary_heatmap=aux_weight > 0, motion_attention=attention,
        frames_in=frames_in, frames_out=frames_out,
        residual_input=bool(m_cfg.get("residual_input", False)), split_residual=split_residual,
        norm_mean=norm_cfg.get("mean", [0.485, 0.456, 0.406]),
        norm_std=norm_cfg.get("std", [0.229, 0.224, 0.225]))).to(device)
    kd = loss_cfg.get("distillation")
    teachers = []
    if kd is not None:
        from ball_detect.models.losses import wasb_distill as distill
        if ((frames_in, frames_out, metric_frames) != (5, 5, 3)
                or not supervise_context or ds_kw["target_type"] != "binary"
                or (cfg.get("quant") or {}).get("enable") or not m_cfg.get("init_from")
                or kd["mode"] not in ("mean", "guided", "mutual", "positive_miss", "three_frame_miss")
                or not 0 < float(kd["weight"]) < math.inf):
            raise ValueError("Distillation requires matched 5/5 binary heatmaps and a positive weight")
        if kd["mode"] == "three_frame_miss" and len(kd["teachers"]) != 1:
            raise ValueError("Expected one frozen 3/3 teacher")
        if kd["mode"] in ("positive_miss", "three_frame_miss") and (
                float(ds_kw["target_radius"]) != 2.5 or float(cfg["data"]["prf"]["threshold"]) != .5):
            raise ValueError("Positive-miss distillation requires radius 2.5 and threshold 0.5")
        if kd["mode"] == "mutual":
            model.peer = distill.load_guide(_abs(kd["peer"]), geometry, device)
        else:
            if not kd["teachers"]:
                raise ValueError("Missing distillation teachers")
            for path in kd["teachers"]:
                guide = distill.load_guide(_abs(path), geometry, device, t_cfg.get("channels_last", False),
                                           frames=3 if kd["mode"] == "three_frame_miss" else 5)
                teachers.append(guide.requires_grad_(False).eval())
    if t_cfg.get("optimizer", "adamw") == "musgd":
        optimizer = _build_musgd(t_cfg, model)
    elif attention:
        fast = list(model.hrnet.motion_attention.parameters())
        ids = {id(p) for p in fast}
        optimizer = _build_optimizer(t_cfg, [
            dict(params=[v for v in model.parameters() if id(v) not in ids]),
            dict(params=fast,lr_scale=float(t_cfg["attention_lr_scale"]))])
    else:
        optimizer = _build_optimizer(t_cfg, model.parameters())

    # loss（名称 + 权重 + 可选的辅助损失）
    base_loss = build_loss(loss_cfg.get("name", "wbce"),
                           gamma=float(loss_cfg.get("gamma", 2.0)),
                           alpha=(None if loss_cfg.get("alpha") is None
                                  else float(loss_cfg.get("alpha"))))
    pos_weight = float(loss_cfg.get("positive_weight", 1.0))
    if pos_weight != 1.0:
        from functools import partial
        if loss_cfg.get("name", "wbce") != "wbce" or not (0 < pos_weight < math.inf):
            raise ValueError("positive_weight requires WBCE and a positive finite value")
        base_loss = partial(base_loss, positive_weight=pos_weight)
    loss_weight = float(loss_cfg.get("weight", 1.0))
    coord_loss_fn = build_coord_loss(loss_cfg)      # None = 未启用（默认，保持旧行为）
    motion_loss_fn = build_motion_loss(loss_cfg)    # None = 未启用（默认）
    smooth_loss_fn = build_smooth_loss(loss_cfg)    # 二阶差分（默认关闭）
    consistency_loss_fn = build_consistency_loss(loss_cfg)  # 相邻窗口（默认关闭）
    recall_loss_fn = build_recall_loss(loss_cfg)            # Tversky 召回约束（默认关闭）

    # 低残差区域抑制：相邻帧残差很小、又不在 GT 球附近的位置，
    # 若预测出热图则重罚。默认关闭。
    #
    # mode:
    #   mean  —— 旧行为：对整块低残差区域的预测值求平均（95% 背景都是静止，
    #            等于把梯度摊到全图，目标亮斑会被稀释）
    #   topk  —— 只罚低残差区域内预测值最高的 top-k（默认前 0.5%）像素，
    #            并可用 min_pred 过滤低置信背景，直接盯住误检亮斑
    supp_cfg = loss_cfg.get("suppression") or {}
    supp_enabled = bool(supp_cfg.get("enabled", False))
    supp_mode = str(supp_cfg.get("mode", "mean")).lower()
    supp_weight = float(supp_cfg.get("weight", 0.1))
    supp_tau = float(supp_cfg.get("tau", 0.02))
    supp_dilate = int(supp_cfg.get("dilate", 5))
    supp_topk_frac = float(supp_cfg.get("topk_frac", 0.005))
    supp_min_pred = float(supp_cfg.get("min_pred", 0.0))
    if supp_mode not in ("mean", "topk"):
        raise SystemExit(f"unknown suppression.mode: {supp_mode} (mean/topk)")
    norm_cfg = m_cfg.get("normalize") or {}
    norm_mean_t = torch.tensor(norm_cfg.get("mean", [0.485, 0.456, 0.406]),
                               device=device).view(1, 3, 1, 1)
    norm_std_t = torch.tensor(norm_cfg.get("std", [0.229, 0.224, 0.225]),
                              device=device).view(1, 3, 1, 1)

    def supp_fn(pred, x, y):
        # x: [B,9,H,W] 归一化 RGB 三帧
        frames = x.chunk(3, dim=1)
        grays = []
        for f in frames:
            f01 = torch.clamp(f * norm_std_t + norm_mean_t, 0.0, 1.0)
            grays.append(0.299 * f01[:, 0:1] + 0.587 * f01[:, 1:2]
                         + 0.114 * f01[:, 2:3])
        r_prev = torch.abs(grays[1] - grays[0])
        r_next = torch.abs(grays[2] - grays[1])
        low = (torch.maximum(r_prev, r_next) < supp_tau).float()   # [B,1,H,W]
        y_dil = F.max_pool2d(y, kernel_size=supp_dilate, stride=1,
                             padding=supp_dilate // 2)
        keep = low * (1.0 - y_dil)                                # [B,3,H,W]
        vals = pred * keep
        if supp_mode == "topk":
            # 只保留高于 min_pred 的静态预测，再取每张热图 top-k 的均值。
            # 分母用 top-k 中非零元素个数，全部低于阈值时该项为 0。
            if supp_min_pred > 0:
                vals = vals * (pred >= supp_min_pred)
            flat = vals.flatten(2)                                # [B,3,H*W]
            k = max(1, int(round(supp_topk_frac * flat.shape[-1])))
            k = min(k, flat.shape[-1])
            top = flat.topk(k, dim=2).values
            denom = (top > 0).float().sum(dim=2).clamp_min(1.0)
            return supp_weight * (top.sum(dim=2) / denom).mean()
        return supp_weight * vals.sum() / keep.sum().clamp_min(1.0)

    # 静止区负样本加权（推荐替代上面的 suppression）：
    # 不新增 loss 项，只把 WBCE 的**背景项**乘以一个逐像素权重
    #     w = 1 + (static_weight - 1) * (1 - motion),
    #     motion = clamp(resid / tau, 0, 1)
    # 运动区 w=1.0；静止区 w=static_weight（config 里直接写这个数字）。
    # 运动区权重恒为 1.0（与 baseline 完全一致，不主动削弱），静止区为 1+alpha。
    # **不做逐样本归一化**：归一化虽然能固定 loss 量级，但会把运动区压到 1 以下
    # （90% 静止的场景里只剩 ~0.36），等于在数据补上之前先放松运动区监督。
    # 代价是背景项整体放大 mean(w) ≤ 1+alpha 倍，属于有界变化，不是 topk 那种无界项。
    negw_cfg = loss_cfg.get("static_neg_weight") or {}
    negw_enabled = bool(negw_cfg.get("enabled", False))
    # 直接暴露「静止区权重」（运动区固定 1.0），与 config 里的数字一一对应：
    #   static_weight: 5.0   <=>  旧的 alpha: 4.0   （w = 1 + alpha）
    if "static_weight" in negw_cfg:
        negw_static_w = float(negw_cfg["static_weight"])
        negw_alpha = negw_static_w - 1.0
    else:
        negw_alpha = float(negw_cfg.get("alpha", 2.0))
        negw_static_w = 1.0 + negw_alpha
    if negw_static_w < 1.0:
        raise SystemExit("static_neg_weight.static_weight 必须 >= 1.0"
                         f"（当前 {negw_static_w}）")
    negw_tau = float(negw_cfg.get("tau", 0.02))
    negw_agg = str(negw_cfg.get("agg", "max")).lower()
    if negw_agg not in ("max", "mean"):
        raise SystemExit(f"unknown static_neg_weight.agg: {negw_agg} (max/mean)")
    if negw_enabled and str(loss_cfg.get("name", "wbce")) not in ("wbce", "wbce_loss"):
        raise SystemExit("static_neg_weight 只支持 loss.name=wbce")

    def motion_weight(x):
        """由相邻帧灰度帧差构造背景项权重，shape [B,1,H,W]。

        运动区 w=1.0（保持 baseline 监督），静止区 w=1+alpha。不做归一化。
        """
        frames = x.chunk(frames_in, dim=1)
        grays = []
        for f in frames:
            f01 = torch.clamp(f * norm_std_t + norm_mean_t, 0.0, 1.0)
            grays.append(0.299 * f01[:, 0:1] + 0.587 * f01[:, 1:2]
                         + 0.114 * f01[:, 2:3])
        diffs = [torch.abs(grays[i + 1] - grays[i])
                 for i in range(len(grays) - 1)]
        resid = (torch.stack(diffs, dim=0).amax(dim=0) if negw_agg == "max"
                 else torch.stack(diffs, dim=0).mean(dim=0))
        motion = torch.clamp(resid / max(negw_tau, 1e-6), 0.0, 1.0)
        w = 1.0 + negw_alpha * (1.0 - motion)
        return w.detach()

    peak_loss_fn = None
    if loss_cfg.get("peak"):
        from ball_detect.models.losses.peak import PeakLoss
        if ds_kw["target_type"] != "binary" or loss_cfg.get("name") != "wbce":
            raise ValueError("peak requires binary targets and WBCE")
        peak_loss_fn = PeakLoss(**loss_cfg["peak"])

    if supervise_context and (loss_cfg.get("name") != "wbce" or
                              any((aux_weight, negw_enabled, supp_enabled, pair_windows,
                                   coord_loss_fn, motion_loss_fn, smooth_loss_fn, consistency_loss_fn,
                                   recall_loss_fn, peak_loss_fn, t_cfg.get("mixup_alpha", 0)))):
        raise ValueError("Masked temporal training supports standalone WBCE only")

    # Only the training objective changes. Keep validation loss on the three
    # common outputs and normalize over valid labels after ignoring padding.
    frame_weights = loss_cfg.get("frame_weights")
    if frame_weights is not None:
        if (not supervise_context or not isinstance(frame_weights, list)
                or len(frame_weights) != frames_out
                or not all(0 < float(w) < math.inf for w in frame_weights)):
            raise ValueError("frame_weights requires one finite positive weight per supervised output")
        frame_weights = torch.tensor(frame_weights, device=device, dtype=torch.float32)

    def loss_fn(pred, y, pred_prev=None, x=None):
        if attention and isinstance(pred,tuple):
            from ball_detect.models.motion_attention import motion_objective, hard_background
            main,prob = pred
            total = loss_weight * matched_context_wbce(main,y,base_loss,frame_weights)
            valid = y[:,:,0,0]>=0
            if loss_cfg.get("attention_weight"):
                total = total + loss_cfg["attention_weight"] * motion_objective(prob,y,valid)
            if loss_cfg.get("mining_weight"):
                total = total + loss_cfg["mining_weight"] * hard_background(main,y,valid)
            return total
        if supervise_context:
            if boost is not None:
                if isinstance(y, (tuple, list)):
                    maps, distances = y
                    if distances.shape != maps.shape[:2] or maps.shape != pred.shape:
                        raise ValueError("Displacement targets do not match the five heatmaps")
                    scale = displacement_weights(distances, **boost)
                    def weighted(p, labels, reduce=False):
                        return base_loss(p, labels, reduce=reduce, positive_weight=pos_weight * scale)
                    return loss_weight * matched_context_wbce(pred, maps, weighted, frame_weights)
                if y.shape[1] != 3:
                    raise ValueError("Missing training displacement labels")
            def supervised(p):
                return loss_weight * matched_context_wbce(p, y, base_loss, frame_weights)
            # The validation loader supplies three common labels and no teacher input.
            if kd is None or y.shape[1] == 3:
                return supervised(pred)
            weight = float(kd["weight"])
            if kd["mode"] == "mutual":
                student, peer = pred
                to_student = distill.penalty(student, peer, y, distill.quality(peer, y) > 0)
                to_peer = distill.penalty(peer, student, y, distill.quality(student, y) > 0)
                return .5 * (supervised(student) + supervised(peer) + weight * (to_student + to_peer))
            if x is None:
                raise ValueError("Teacher training requires the same augmented input")
            if kd["mode"] == "three_frame_miss":
                soft, keep = distill.three_frame_missed_targets(teachers[0], x, y, pred)
                return supervised(pred) + weight * distill.missed_penalty(pred, soft, y, keep)
            if kd["mode"] == "positive_miss":
                soft, keep = distill.missed_targets(teachers, x, y, pred)
                return supervised(pred) + weight * distill.missed_penalty(pred, soft, y, keep)
            soft, keep = distill.targets(teachers, x, y, kd["mode"] == "guided")
            return supervised(pred) + weight * distill.penalty(pred, soft, y, keep)
        aux = None
        if isinstance(pred, tuple):
            pred, aux = pred
        if negw_enabled and x is not None:
            base = wbce_neg_weighted(pred, y, motion_weight(x))
        else:
            base = base_loss(pred, y)
        total = loss_weight * base
        if aux is not None:
            total = total + aux_weight * auxiliary_wbce(aux, y, base_loss)
        if peak_loss_fn is not None:
            total = total + peak_loss_fn(pred, y)
        if coord_loss_fn is not None:
            total = total + coord_loss_fn(pred, y)
        if motion_loss_fn is not None:
            total = total + motion_loss_fn(pred, y)
        if smooth_loss_fn is not None and getattr(smooth_loss_fn, "active", True):
            total = total + smooth_loss_fn(pred, y)
        if consistency_loss_fn is not None and pred_prev is not None:
            total = total + consistency_loss_fn(pred, y, pred_prev)
        if recall_loss_fn is not None:
            total = total + recall_loss_fn(pred, y, base=loss_weight * base)
        return total

    start_epoch = 0
    best = {"f1": -1.0, "recall": -1.0}
    # early stopping 监控 selection 对应的指标。
    # patience=0 关闭。min_delta 用来忽略平台期的正常波动。
    es_patience = int(t_cfg.get("early_stop_patience", 0) or 0)
    es_min_delta = float(t_cfg.get("early_stop_min_delta", 1e-3))
    es_min_epochs = int(t_cfg.get("early_stop_min_epochs", 0))
    es_best = -1.0
    es_wait = 0
    es_best_epoch = -1
    quant_cfg = cfg.get("quant") or {}
    quant_enabled = bool(quant_cfg.get("enable", False))
    if args.resume:
        prior = ckpt.get("geometry")
        if (prior is not None and prior != geometry) or (prior is None and geometry["halfpixel"]):
            raise SystemExit(f"resume 坐标配置不一致: {prior} -> {geometry}。切换映射请使用 model.init_from 微调")
        if quant_enabled:
            # QAT checkpoint 的权重键属于 prepare() 之后的模型（BN 已折叠），
            # 必须在 prepare 之后再加载，这里先跳过。
            print("resume: QAT checkpoint，权重/优化器稍后在 prepare 之后恢复")
        else:
            resume_state = _strip_module_prefix(ckpt.get("model") or ckpt.get("model_ema"))
            if model.peer is not None:
                resume_state.update(ckpt["peer_model"])
            model.load_state_dict(resume_state)
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        # best 门槛的恢复：新 checkpoint 直接存了 best_tracking（**更新后**的门槛），
        # 原样恢复最准。旧格式（没有这个键）不播种 —— 它们的 val_metrics 只含主集
        # g8-10（约 0.98），拿来当合并口径的门槛会高得多，best 永远刷不新。
        # A previous Top1 score is not a valid baseline for candidate recall.
        prior_scores = ckpt.get("val_nonoverlap" if use_full else "val_center") or {}
        if eval_decode == "concomp" and prior_scores.get("matching") != "all_candidates":
            print("resume: 旧评测与全候选匹配口径不同，重新累计选优及早停指标")
            args.reset_best = True
        bt = ckpt.get("best_tracking")
        if bt and not args.reset_best:
            best.update({k: int(v) if k == "nonoverlap_epoch" else float(v) for k, v in bt.items()})
            print(f"resume: best 门槛从 best_tracking 恢复: "
                  f"{ {k: round(v, 4) for k, v in best.items()} }")
        else:
            reason = "--reset-best" if args.reset_best else "无 best_tracking"
            print(f"resume: {reason}，best 门槛从 -1 重新开始")
        es = ckpt.get("early_stop")
        if es and not args.reset_best and es.get("metric", "f1") == selection:
            es_best = float(es.get("best", -1.0))
            es_wait = int(es.get("wait", 0))
            es_best_epoch = int(es.get("best_epoch", -1))
            print(f"resume: early_stop 状态 best={es_best:.4f} "
                  f"wait={es_wait} "
                  f"best_epoch={es_best_epoch + 1 if es_best_epoch >= 0 else -1}")
        print(f"resume from {args.resume}: 从 epoch {start_epoch + 1} 继续")
    else:
        # 两条起手路径，init_from 优先（同时配了就以它为准，不静默被 pretrained 覆盖）：
        #   init_from  —— 本仓库 run 产出的 checkpoint，灌**完整** model（键带 "hrnet." 前缀）
        #   pretrained —— 官方 WASB 权重，只认 {"model_state_dict": <无前缀 hrnet 键>}，只灌 hrnet
        init_from = m_cfg.get("init_from")
        if init_from:
            ckpt = torch.load(_abs(init_from), map_location="cpu", weights_only=False)
            key = m_cfg.get("init_from_key", "model_ema")   # "model" = 非 EMA 权重
            sd = ckpt.get(key)
            if sd is None:
                raise SystemExit(f"init_from {init_from} 里没有 {key!r}（可选：{list(ckpt)}）")
            sd = _strip_module_prefix(sd)
            # 多帧模型：把旧 3 帧权重的 conv1/输出头扩成目标帧数
            sd = _expand_frame_weights(sd, frames_in, frames_out)
            # Preserve all RGB columns and zero-initialize the residual columns.
            if bool(m_cfg.get("residual_input", False)) and branch != "fusion":
                for name in ("hrnet.conv1.weight", "conv1.weight"):
                    w = sd.get(name)
                    if w is not None and w.shape[1] == 3 * frames_in:
                        new = w.new_zeros(w.shape[0], 3 * frames_in + (2 if split_residual else 1),
                                          *w.shape[2:])
                        new[:, :3 * frames_in] = w
                        sd[name] = new
            # Only initialize a newly attached module if the whole module is absent.
            for prefix in ("hrnet.motion_attention.", "hrnet.motion_stem.", "hrnet.shallow_skip.", "hrnet.aux_head.", "hrnet.temporal_stem.", "hrnet.temporal_down.", "peer."):
                if not any(k.startswith(prefix) for k in sd):
                    sd.update({k:v for k,v in model.state_dict().items() if k.startswith(prefix)})
            missing, unexpected = model.load_state_dict(sd, strict=False)
            if missing or unexpected:
                # 静默 mismatch 会让「基于 v5」名不副实，直接炸出来
                raise SystemExit(f"init_from 权重不匹配: missing={missing} unexpected={unexpected}")
            print(f"init_from {init_from} [key={key}]: 加载 {len(sd)} 张量 "
                  f"(epoch={ckpt.get('epoch')}, 该 ckpt 的 val_metrics={ckpt.get('val_metrics')})")
        else:
            pretrained = m_cfg.get("pretrained")
            if pretrained:
                sd = torch.load(_abs(pretrained), map_location="cpu", weights_only=False)["model_state_dict"]
                sd = _expand_frame_weights(sd, frames_in, frames_out)
                model.hrnet.load_state_dict(sd, strict=True)
                if rank == 0:
                    print(f"pretrained={pretrained} key=model_state_dict tensors={len(sd)} strict=True", flush=True)

    # DDP 包装放在 init_from/pretrained 加载**之后**：权重键不能带 "module." 前缀。
    # raw_model 是原始 WasbWrapper —— 评测（raw_model.hrnet）和 checkpoint
    # （state_dict 无 "module." 前缀）都用它，保证与单卡产出格式一致。
    # 默认从 YAML 读（train.channels_last），CLI 仍可覆盖
    channels_last = bool(args.channels_last or t_cfg.get("channels_last", False))

    # ---- QAT：必须在 fp32 权重加载完之后 prepare（BN 折叠会重排权重） ----
    quantizer = None
    if quant_enabled:
        from ball_detect.engine.qat import (build_qat_model, describe_qat, qat_step,
                                            check_qat_health, set_final_qat_state)
        from ball_detect.models.deploy import HRNetDeploy

        if channels_last:
            print("quant: channels_last 与 QAT 不兼容，已关闭")
            channels_last = False

        # 从 fp32 best 热启动（可选；不设就用 init_from/pretrained 的结果）
        start_from = quant_cfg.get("start_from")
        if start_from:
            _ck = torch.load(_abs(start_from), map_location="cpu", weights_only=False)
            _sd = _ck.get(quant_cfg.get("start_from_key", "model_ema"))
            if _sd is None:
                raise SystemExit(f"quant.start_from {start_from} 里没有 "
                                 f"{quant_cfg.get('start_from_key')!r}")
            model.load_state_dict(_strip_module_prefix(_sd), strict=False)
            print(f"quant.start_from {start_from}: 热启动 "
                  f"(epoch={_ck.get('epoch')}, {len(_sd)} 张量)")

        steps_per_epoch = max(1, len(train_loader))

        def _milestone(epoch_key: str, default: float = -1) -> int:
            v = float(quant_cfg.get(epoch_key, default))
            return -1 if v < 0 else int(round(v * steps_per_epoch))

        qcfg = dict(quant_cfg)
        # coremltools 的 prepare() 把观察器和 fake-quant **都关着**，全靠 step()
        # 在指定 step 打开。所以第一个里程碑必须是 0（第一轮之后开始观察），
        # 设成 -1 会让观察器永远不开、scale 停在标量，一开 fake-quant 就维度报错。
        qcfg["milestones"] = [
            0,                                       # 开始观察（第一轮之后）
            _milestone("fakequant_start_epoch", 1),  # 开始模拟量化
            _milestone("obs_stop_epoch", 8),         # 冻结激活 scale
            _milestone("freeze_bn_epoch", 8),        # 冻结 BN 统计
        ]
        example_shape = (1, 3 * frames_in, int(m_cfg.get("height", 288)),
                         int(m_cfg.get("width", 512)))
        deploy = HRNetDeploy(model.hrnet, sigmoid=True)  # 与 WasbWrapper 等价
        model, quantizer = build_qat_model(deploy, qcfg, example_shape)

        # prepare 之后参数集合变了（Conv+BN 融合），优化器必须重建
        optimizer = (_build_musgd(t_cfg, model) if t_cfg.get("optimizer") == "musgd"
                     else _build_optimizer(t_cfg, model.parameters()))
        if args.resume:
            q_sd = ckpt.get("model_qat") or ckpt.get("model")
            if q_sd is None:
                raise SystemExit("resume: QAT checkpoint 里没有 model_qat")
            model.load_state_dict(q_sd)
            optimizer.load_state_dict(ckpt["optimizer"])
            # milestones 按 optimizer step 计数；不恢复的话续训会把观察器/fake-quant
            # 重新从头打开一遍（scale 被重新校准，前面学到的全丢）
            q_step = ckpt.get("quant_step")
            quantizer._step_count = (int(q_step) if q_step is not None
                                     else start_epoch * steps_per_epoch)
            print(f"resume: QAT 权重与优化器已恢复（quant_step={quantizer._step_count}）")
            # batch 变了 → steps_per_epoch 变 → 重算的 milestones 与已走步数对不上。
            # 若已经过了 fake-quant 起点，直接把模型钉在最终阶段（观察器关/BN 冻结）。
            if quantizer._step_count >= int(qcfg["milestones"][1]) > 0:
                set_final_qat_state(model, quantizer)
                print("resume: 已越过 fake-quant 起点，直接进入冻结阶段"
                      "（fake-quant 开 / 观察器关 / BN 冻结，milestones 置空）")
        print(f"quant: scheme={qcfg.get('scheme', 'affine')} "
              f"milestones={qcfg['milestones']} steps/epoch={steps_per_epoch}")
        print(f"quant: modules {describe_qat(model)}")

    on_step_fn = (lambda: qat_step(quantizer)) if quantizer is not None else None

    if channels_last:
        # 权重统一转 channels_last，输入张量由 Trainer 同步转换（数值等价）
        model = model.to(memory_format=torch.channels_last)

    raw_model = model
    if distributed:
        # find_unused_parameters=True：HRNet 的 stage4 按官方 WASB 配置建了全部
        # 分支的 fuse_layers，但 out_scales=(0,) 只用 scale 0 —— 其余 3 个分支的
        # 融合层在前向中不可达（单卡时本就无梯度）。这些权重不能删（要兼容
        # v4 checkpoint 的键），所以让 DDP 显式允许未使用参数。
        # broadcast_buffers=False：验证只在 rank0 跑，rank1 不走 DDP forward；
        # 开着的话 rank0 第一次 eval forward 会等 rank1 一起 broadcast buffer 而死锁。
        # BN running stats 各 rank 各自维护，保存的是 rank0 那份，口径不变。
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=True, broadcast_buffers=False)

    scheduler = _build_scheduler(t_cfg, optimizer, start_epoch)

    project = Path(_abs(o_cfg.get("project", "runs")))
    out_dir = project / o_cfg.get("name", "wasb_finetune")
    out_dir.mkdir(parents=True, exist_ok=True)

    def _mem(tag: str):
        """记录 CUDA 显存：峰值(本段) / 已向驱动申请(reserved) / 当前活跃(allocated)。

        分段的做法：调用方在每段开始时 ``torch.cuda.reset_peak_memory_stats()``，
        这样 peak_* 只反映**这一段**。判断显存暴涨到底出在训练还是评测，看这两段就够。

        ``peak_reserved`` 才是 nvidia-smi 显示的那个数（含 allocator 缓存）；
        ``peak_alloc`` 是真正被张量占用的量。两者差距大 = allocator 在留缓存。
        """
        if not torch.cuda.is_available():
            return
        MB = 2 ** 20
        _log(f"      [mem:{tag}] peak_alloc {torch.cuda.max_memory_allocated()/MB:.0f} MB"
             f" | peak_reserved {torch.cuda.max_memory_reserved()/MB:.0f} MB"
             f" | now_alloc {torch.cuda.memory_allocated()/MB:.0f} MB"
             f" | now_reserved {torch.cuda.memory_reserved()/MB:.0f} MB")

    def _log(msg: str):
        # DDP 下只有 rank0 打日志；所有输出统一进 stdout（由启动方重定向到 stdout.log）
        if rank != 0:
            return
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    stable_eval = bool(t_cfg.get("parallel_eval", False))
    distributed_eval = distributed and stable_eval
    if stable_eval and (quant_enabled or eval_decode != "concomp" or protocol != "all"
                        or frames_in not in (3, 5, 7) or metric_frames != 3):
        raise ValueError("parallel_eval requires three-output, non-QAT WASB all/concomp")
    _log(f"validation ranks={world_size if distributed_eval else 1} "
         f"fixed_cudnn={stable_eval} batch={eval_batch} "
         f"val_loss_every={t_cfg.get('val_loss_every', 1)}")

    def wait_for_selection(trainer):
        dist.barrier(device_ids=[local_rank])
        stop_t = torch.zeros(1, dtype=torch.int32, device=device)
        dist.broadcast(stop_t, src=0)
        trainer.should_stop = bool(stop_t.item())

    def on_epoch_end(trainer, epoch, train_loss, val_metrics):
        nonlocal es_best, es_wait, es_best_epoch
        if not trainer.eval_due:
            return
        np_state = np.random.get_state()
        rng = dict(cpu=torch.get_rng_state(), python=random.getstate(),
                   numpy=(np_state[0], np_state[1].tolist(), *np_state[2:]),
                   cuda=torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None)
        rng_states = [rng]
        if distributed:
            rng_states = [None] * world_size if rank == 0 else None
            dist.gather_object(rng, rng_states, dst=0)
        if distributed and rank != 0 and not distributed_eval:
            wait_for_selection(trainer)
            return
        actual_epoch = start_epoch + epoch
        # 训练段刚结束：先记录并清零峰值，再看评测段要多少
        _mem("train")
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        val_loss = val_metrics["val_loss"] if val_metrics else None
        # model = 默认非 EMA（训练）权重；model_ema = EMA 权重（供对比/推理）
        # raw_model = WasbWrapper（DDP 下经 .module 取出），键不带 "module." 前缀
        model_weights = {k: v.detach().clone()
                         for k, v in _strip_module_prefix(raw_model.state_dict()).items()}
        if quant_enabled:
            # fp16 下 round(x/scale) 可能溢出；observer 一旦写入 inf 就再也回不来。
            # 每轮检查一次，尽早发现（正常情况不打印）。
            _h = check_qat_health(raw_model)
            if _h["n_bad_observers"] or _h["n_bad_params"]:
                _log(f"WARNING: QAT 健康检查失败 —— observer scale 非有限 "
                     f"{_h['n_bad_observers']} 个 {_h['bad_observers']} | "
                     f"参数非有限 {_h['n_bad_params']} 个。"
                     f"若是 fp16 溢出，改 train.amp: bf16 重跑")
        if rank == 0 and trainer.ema is not None:
            trainer.ema.apply_shadow()
        # 解码方式由 config 的 prf.decode 决定（默认 dark）。事后用 heatmap_eval
        # 评 checkpoint 时要传同一个 --decode，否则数字不可比。
        # QAT 模型对外已经是概率（sigmoid 在图里），评测时不要再套一次
        eval_model = raw_model if quant_enabled else raw_model.hrnet
        splits, centers, filled = {}, {}, {}
        full_results = {}
        evaluator = parallel_evaluate if distributed_eval else evaluate
        replica = synchronized_copy(eval_model) if distributed_eval else nullcontext(eval_model.eval())
        # Serial fallback uses the same deterministic forward as parallel evaluation.
        flags = (torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True,
                                            allow_tf32=True)
                 if stable_eval and not distributed_eval else nullcontext())
        with replica as eval_model, flags:
            for name, ds, norm in eval_sets:
                records = []
                t0 = time.monotonic()
                _log(f"eval {name} windows={len(ds)} threshold={eval_threshold} protocol={protocol}")
                splits[name] = evaluator(
                    eval_model, ds, device, normalize=norm, mode=eval_decode,
                    threshold=eval_threshold, protocol=protocol,
                    batch_size=eval_batch, blur_kernel_size=dark_kernel,
                    fast_dark=eval_fast_dark, traj_fly=True, fly_thresh_vis=fly_thresh_vis,
                    fly_thresh_neg=fly_thresh_neg, fly_max_gap=fly_max_gap,
                    already_sigmoid=quant_enabled, skip_unusable=True, records_out=records,
                    # For a full-frame run keep historical sliding/center scores unchanged.
                    match_candidates=not use_full, log_every=200)
                if use_full:
                    full_results[name] = parallel_evaluate(
                        eval_model, full_sets[name], device, distributed=distributed_eval,
                        records_out=[], normalize=norm, mode=eval_decode, threshold=eval_threshold,
                        match_candidates=True,
                        protocol="all", batch_size=eval_batch, traj_fly=True,
                        fly_thresh_vis=fly_thresh_vis, fly_thresh_neg=fly_thresh_neg,
                        fly_max_gap=fly_max_gap, already_sigmoid=quant_enabled, skip_unusable=True)
                if rank != 0:
                    continue
                centers[name], filled[name] = center_metrics(records, radius, metric_frames // 2)
                _log(f"eval {name} seconds={time.monotonic()-t0:.1f} "
                     f"outputs={len(records)} centers={centers[name].total} "
                     f"center R4={centers[name].localized_recall(4):.5f} "
                     f"consensus R4={filled[name].localized_recall(4):.5f}")
        if rank != 0:
            del eval_model
            wait_for_selection(trainer)
            return
        expected = t_cfg.get("eval_counts")
        if expected:
            actual = dict(windows=len(val_tracknet_ds) + sum(len(ds) for _, ds, _ in extra_eval),
                          outputs=sum(v.total for v in splits.values()),
                          centers=sum(v.total for v in centers.values()),
                          negative=sum(v.neg_frames for v in centers.values()))
            if actual != expected:
                raise RuntimeError(f"Refusing to select on incomplete validation: {actual} != {expected}")
        if use_full:
            full = nonoverlap.summarize(full_sets, full_results, centers)
            full_splits = {n: nonoverlap.localized(v) for n, v in full_results.items()}
            for name, result in [*full_splits.items(), ("TOTAL", full)]:
                _log(f"nonoverlap {name} frames={result['frames']} "
                     f"P4={result['p4']:.5f} R4={result['r4']:.5f} F1@4={result['f1_at_4']:.5f} "
                     f"P2={result['p2']:.5f} R2={result['r2']:.5f} F1@2={result['f1_at_2']:.5f} "
                     f"negFP={result['neg_fp_rate']:.5f} RMSE={result['rmse']:.5f} "
                     f"matching=all_candidates top1_R4={result['top1_r4']:.5f} "
                     f"multi_frames={result['multi_frames']} candidates={result['candidate_count']} "
                     f"candidate_P4={result['candidate_p4']:.5f}")
        m = splits.pop("main")
        extra_m = splits
        center = merge_metrics(list(centers.values())).summary()
        consensus = merge_metrics(list(filled.values())).summary()
        for name, summary in [("center", center), ("consensus", consensus)]:
            _log(f"{name} P={summary['precision']:.5f} R4={summary['r4']:.5f} "
                 f"R2={summary['r2']:.5f} negFP={summary['neg_fp_rate']:.5f} "
                 f"TP={summary['tp']} FP1={summary['fp1']} FP2={summary['fp2']} FN={summary['fn']}")
        _mem("eval")                      # 评测段峰值（这一段前面已 reset）
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        if trainer.ema is not None:
            model_ema = {k: v.detach().clone()
                         for k, v in _strip_module_prefix(raw_model.state_dict()).items()}
            trainer.ema.restore()
        else:
            model_ema = None
        # ⚠️ best 按**所有验证集合并**后的指标选（g8-10 + event_test 的帧混在一起算），
        # 而不是只看主集。合并是严格的（TP/TN/FP1/FP2/FN 相加、sq_errors 拼接），
        # 等价于「把所有测试样本的预测拼起来一次性统计」。
        # 2026-10-17 用户要求：「best 应该是 g8-10 然后 event_test 上最好的」。
        m_best = merge_metrics([m, *extra_m.values()])
        s = m_best.summary()
        s_main = m.summary()
        extra_s = {k: v.summary() for k, v in extra_m.items()}

        # negFP 约束：只看 P/R/F1 会选出「高召回 + 大量负样本误报」的模型
        # （实测 temporal_best 的 negFP 17.97%，但 F1 最高）。启用后，
        # 只有合并口径 negFP <= 阈值的 epoch 才能成为 best_f1 / best_r。
        # 未启用时行为与历史完全一致。per-set best（best_f1_g8-10 等）不约束，
        # 它们只用于分集诊断。
        max_fly = t_cfg.get("best_max_fly_rate")
        max_fly = None if max_fly is None else float(max_fly)
        # 精度下限：召回优先时防止选出「全报」的模型（部署侧轨迹模块只能过滤误报，
        # 预测满天飞仍然拖垮后处理）。None = 不约束。
        min_prec = t_cfg.get("best_min_precision")
        min_prec = None if min_prec is None else float(min_prec)
        eligible = ((max_fly is None or s["fly_rate"] <= max_fly)
                    and (min_prec is None or s["precision"] >= min_prec))

        # ---- 先更新 best 门槛，再落盘（这样 best_tracking 存的是更新后的值）----
        # 三套 best：
        #   best_f1.pt           汇总合并口径 —— 主口径，受 negFP 约束
        #   best_f1_g8-10.pt     主集（prf.root + prf.games），只按 F1（诊断用，不约束）
        #   best_f1_<extra>.pt   每个附加集各一份（event_test / gameset），同上
        # 另保留 best_r.pt（汇总 R 最好的那份，同样受 negFP 约束）。
        # marks 只记录到 checkpoint 的 best_updated 字段，**不打印到日志**。
        marks = []
        cands = [("f1_main", s_main, "best_f1_g8-10.pt", "g8-10")]
        cands += [(f"f1_{n}", es, f"best_f1_{n}.pt", n) for n, es in extra_s.items()]
        to_save = []
        # 主口径 best_f1：negFP 约束下按 F1 选；被约束挡掉的最高 F1 另存
        # best_f1_unconstrained.pt，保留「只看 P/R 会选谁」的对照。
        if max_fly is not None and s["f1"] > best.get("f1_unconstrained", -1.0):
            best["f1_unconstrained"] = s["f1"]
            to_save.append("best_f1_unconstrained.pt")
            marks.append("uF1")
        if eligible:
            if s["f1"] > best.get("f1", -1.0):
                best["f1"] = s["f1"]
                best["f1_fly_rate"] = s["fly_rate"]
                to_save.append("best_f1.pt")
                marks.append("F1")
        elif s["f1"] > best.get("f1", -1.0):
            reasons = []
            if max_fly is not None and s["fly_rate"] > max_fly:
                reasons.append(f"fly {s['fly_rate']*100:.2f}%>{max_fly*100:.1f}%")
            if min_prec is not None and s["precision"] < min_prec:
                reasons.append(f"P {s['precision']:.3f}<{min_prec:.3f}")
            marks.append("skip-F1(" + ", ".join(reasons) + ")")
        for key, sub, fname, mark in cands:
            if sub["f1"] > best.get(key, -1.0):
                best[key] = sub["f1"]
                to_save.append(fname)
                marks.append(mark)
        # best_r 同样受 negFP 约束：否则「高召回但乱报」的 epoch 会被选中。
        if eligible and s["recall"] > best.get("recall", -1.0):
            best["recall"] = s["recall"]
            to_save.append("best_r.pt")
            marks.append("R")
        elif not eligible and s["recall"] > best.get("recall_unconstrained", -1.0):
            best["recall_unconstrained"] = s["recall"]

        # Keep legacy scores, and select a separate raw-center checkpoint under explicit constraints.
        center_ok = _eligible_center(center, t_cfg)
        if center_ok and center["r4"] > best.get("center_r4", -1.):
            best["center_r4"] = center["r4"]
            to_save.append("best_center_r4.pt")
            marks.append("center_R4")
        elif not center_ok:
            _log("center R@4 outside precision or negative FP budget")
        stop = False
        score = center["r4"] if selection == "center_r4" else s["f1"]
        allowed = center_ok if selection == "center_r4" else True
        if use_full:
            score = full["r4"]
            allowed = nonoverlap.eligible(full, t_cfg)
            if allowed and score > best.get(selection, -1.):
                best[selection] = score
                best["nonoverlap_epoch"] = actual_epoch
                to_save.append("best_nonoverlap_r4.pt")
                marks.append(selection)
            best_epoch = best["nonoverlap_epoch"] + 1 if selection in best else None
            _log(f"selection={selection} windows={full['windows']} eligible={allowed} "
                 f"best_R4={best.get(selection)} best_epoch={best_epoch}")
        if es_patience > 0:
            improved = allowed and score > es_best + es_min_delta
            if improved:
                es_best = score
                es_wait = 0
                es_best_epoch = actual_epoch
            else:
                es_wait += 1
            if es_best_epoch >= 0 and es_wait >= es_patience and (actual_epoch + 1) >= es_min_epochs:
                stop = True
                _log(f"EARLY STOP: 连续 {es_wait} 轮没有 {selection} 提升 > "
                     f"{es_min_delta}（best {es_best:.4f} "
                     f"@ep{es_best_epoch + 1}）")

        state = {
            "geometry": geometry,
            "config": cfg,
            "inference": {"consensus_radius": radius, "threshold": eval_threshold},
            "val_center": center,
            "val_consensus": consensus,
            "val_center_splits": {n: v.summary() for n, v in centers.items()},
            "val_consensus_splits": {n: v.summary() for n, v in filled.items()},
            "ema_updates": trainer.ema.updates if trainer.ema else 0,
            "scaler": trainer.scaler.state_dict(),
            "rng_states": rng_states,
            "model": model_weights,
            "model_ema": model_ema,
            "epoch": actual_epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_metrics": s,              # 保留历史滑窗汇总
            "val_metrics_main": s_main,
            "val_metrics_extra": extra_s,
            # best_tracking 记的是**更新后**的门槛；resume 时直接恢复它，
            # 不再依赖「从 val_metrics 播种」那套（会差一个 epoch，且旧 ckpt 口径不同）。
            "best_tracking": dict(best),
            # 本轮刷新了哪些 best 文件（只入库，不打印）
            "best_updated": list(marks),
            "early_stop": {"metric": selection, "best": es_best, "wait": es_wait,
                           "best_epoch": es_best_epoch},
            "optimizer": trainer.optimizer.state_dict(),
        }
        if use_full:
            state.update(val_nonoverlap=full, val_nonoverlap_splits=full_splits,
                         selection_metric=selection, selection_eligible=allowed)
            state["inference"].update(stride=frames_out, consensus_radius=0., tail="repeat_last")
        if kd is not None and kd["mode"] == "mutual":
            for field in ("model", "model_ema"):
                if state[field] is not None:
                    state["peer_" + field] = distill.split_peer(state[field])
        if quant_enabled:
            # QAT 的权重键属于 prepare() 之后的模型；导出脚本按同一份 quant 配置
            # 重建结构后再 load。model_ema 在 QAT 下恒为 None。
            state["quant"] = {
                "scheme": qcfg.get("scheme", "affine"),
                "milestones": qcfg["milestones"],
                "steps_per_epoch": steps_per_epoch,
                "start_from": quant_cfg.get("start_from"),
                "quant_step": int(getattr(quantizer, "_step_count", 0)),
                "frames_in": frames_in,
                "frames_out": frames_out,
                "height": int(m_cfg.get("height", 288)),
                "width": int(m_cfg.get("width", 512)),
            }
        for fname in to_save:
            _save_checkpoint(state, out_dir / fname)
        _save_checkpoint(state, out_dir / "last.pt")
        if use_full:
            report = dict(epoch=actual_epoch + 1, selection=selection, eligible=allowed,
                          best_epoch=best_epoch,
                          best_r4=best.get(selection), threshold=eval_threshold, stride=frames_out,
                          nonoverlap=full, splits=full_splits,
                          center=nonoverlap.localized(merge_metrics(list(centers.values()))),
                          consensus=nonoverlap.localized(merge_metrics(list(filled.values()))),
                          sliding=nonoverlap.localized(m_best))
            folder = out_dir / "validation"
            folder.mkdir(exist_ok=True)
            target = folder / f"epoch_{actual_epoch + 1:03d}.json"
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            temp.replace(target)
        _log(f"val_loss(raw)={val_loss} selected={marks} ema_updates={state['ema_updates']}")
        # ---- 日志排版：总指标首行加粗高亮，分集行固定列宽对齐 ----
        # log_color=false 可关闭 ANSI（默认 true；重定向到文件后 tail 仍能渲染）
        use_color = bool(t_cfg.get("log_color", True))
        width = 12

        # 高亮的是**关键指标数值**，不是行标签：P/R/MDE 青色加粗，F1 黄色加粗，
        # negFP 超阈值时红色（其余青色）。
        def _v(text: str, style: str = "1;36") -> str:
            return f"\033[{style}m{text}\033[0m" if use_color else text

        def _num(x, spec: str = ".4f", style: str = "1;36") -> str:
            return _v(format(x, spec), style)

        def _fly_style(rate: float) -> str:
            return "1;31" if (max_fly is not None and rate > max_fly) else "1;36"

        lr_now = trainer.optimizer.param_groups[0]["lr"]
        es_txt = f" | es {es_wait}/{es_patience}" if es_patience > 0 else ""
        _log(f"epoch {actual_epoch + 1:3d} | train_loss {train_loss:.5f} "
             f"| lr {lr_now:.2e}{es_txt}")
        total_line = (
            f"{'TOTAL':<{width}s}"
            + f" | P {_num(s['precision'])} | R {_num(s['recall'])}"
            + f" | R4 {s['r4']:.5f} R2 {s['r2']:.5f}"
            + f" | F1 {_num(s['f1'], style='1;33')}"
            + f" | MDE {_num(s['mde'], '.2f')}"
            + f" | flyRate {_num(s['fly_rate']*100, '.2f', _fly_style(s['fly_rate']))}%"
            + f" ({s['fly_total']}/{s['fly_judged']})"
            + f" | negFP {s['neg_fp_rate']*100:.2f}% | frames {m_best.total}"
        )
        _log(("SLIDING " if use_full else "") + total_line)
        rows = [(f"main g{prf_games[0]}-{prf_games[-1]}", s_main)]
        rows += [(name, es) for name, es in extra_s.items()]
        for name, sub in rows:
            _log(f"{name:<{width}s}"
                 + f" | P {_num(sub['precision'])} | R {_num(sub['recall'])}"
                 + f" | F1 {_num(sub['f1'], style='1;33')}"
                 + f" | MDE {_num(sub['mde'], '.2f')}"
                 + f" | flyRate {_num(sub['fly_rate']*100, '.2f', _fly_style(sub['fly_rate']))}%"
                 + f" ({sub['fly_total']}/{sub['fly_judged']})"
                 + f" | negFP {sub['neg_fp_rate']*100:.2f}%")
        # 广播 early-stop 标志；barrier 让等在 on_epoch_end 门口的其它 rank 继续
        stop_t = torch.tensor([1 if stop else 0], dtype=torch.int32, device=device)
        if distributed:
            dist.barrier(device_ids=[local_rank])
            dist.broadcast(stop_t, src=0)
        trainer.should_stop = bool(stop_t.item())

    _log(f"config={args.config} geometry={geometry}")
    if use_full:
        _log(f"primary=nonoverlap_r4 matching=all_candidates stride={frames_out} tail=repeat_last "
             f"P4>={t_cfg['nonoverlap_min_precision']} negFP<={t_cfg['nonoverlap_max_neg_fp_rate']} "
             f"frames={sum(ds.real_count for ds in full_sets.values())} "
             f"windows={sum(len(ds) for ds in full_sets.values())}")
    _log(f"train_clips={len(train_clips)} val_clips={len(val_clips)} "
         f"train={len(train_ds)} val={len(val_ds)} device={device}")
    # 注意 _abs() 返回的是 str，不是 Path —— 别在上面直接取 .name
    _log(f"prf(main)={Path(prf_root).name} games={list(prf_games)} "
         f"n={len(val_tracknet_ds)}"
         + "".join(f" | prf(extra)={n} n={len(d)}" for n, d, _ in extra_eval))
    if supervise_context:
        _log(f"{frames_in}-in/{frames_out}-out: masked outer targets, middle three metrics, center index {frames_out//2}")
    if attention:
        _log(f"motion_attention={attention} aux={loss_cfg['attention_weight']} mining={loss_cfg['mining_weight']} lrs={[g['lr'] for g in optimizer.param_groups]}")
    _log(f"feature_branch={branch or 'none'} multiscale_weight={aux_weight}")
    _log(f"model={m_cfg.get('type')} frames={frames_in}/{frames_out} "
         f"input_mode={m_cfg.get('input_mode')} sigma={d_cfg.get('sigma')} "
         f"target_type={d_cfg.get('target_type', 'heatmap')} "
         f"target_radius={d_cfg.get('target_radius')} "
         f"decode={eval_decode} dark_kernel={dark_kernel} "
         f"normalize={m_cfg.get('normalize')}")
    if negw_enabled:
        _log(f"static_neg_weight: static_weight={negw_static_w} "
             f"tau={negw_tau} agg={negw_agg} "
             f"(WBCE 背景项逐像素加权：运动区=1，静止区={negw_static_w}，不归一化)")
    _log(f"aug={a_cfg} optimizer={t_cfg.get('optimizer')} lr={t_cfg.get('lr')} "
         f"scheduler={t_cfg.get('lr_scheduler')} epochs={t_cfg.get('epochs')} "
         f"batch={batch} amp={t_cfg.get('amp')} resume_from={start_epoch} "
         f"world_size={world_size} effective_batch={batch * world_size} "
         f"ema_decay={t_cfg.get('ema_decay', 0.0)} "
         f"grad_clip={t_cfg.get('grad_clip', 0.0)} "
         f"eval_batch={eval_batch} eval_fast_dark={eval_fast_dark} "
         f"residual_input={bool(m_cfg.get('residual_input', False))} "
         f"fly_thresh_vis={fly_thresh_vis} fly_thresh_neg={fly_thresh_neg} "
         f"fly_max_gap={fly_max_gap} "
         f"best_max_fly_rate={t_cfg.get('best_max_fly_rate')} "
         f"early_stop_patience={es_patience} early_stop_min_delta={es_min_delta} "
         f"early_stop_min_epochs={es_min_epochs}")
    _log(f"output -> {out_dir}")

    _log(f"fast_input={train_ds.fast_input} workers={workers}")
    _log(f"train_sampler={type(train_loader.sampler).__name__} batches_per_rank={len(train_loader)} "
         f"difficulty_sampling={bool(diff_sampling)} epoch_sampling={bool(epoch_sampling)}")
    _log(f"loss={loss_cfg}")
    _log(f"gapped_skipped={train_ds.gapped_windows} selection={selection} consensus={radius}")
    def on_epoch_start(epoch):
        loader_rng.manual_seed(seed + epoch * world_size + rank)
        # smooth warmup：start_epoch 之前不启用（预测不可靠时会把噪声当平滑约束）
        if smooth_loss_fn is not None:
            smooth_loss_fn.set_epoch(epoch)

    # 训练精度：amp 可以是 true/false（= fp16/关闭）或 "fp16"/"bf16"。
    # QAT 也允许开，但 fp16 下 fake-quant 有 scale 溢出风险，见 on_epoch_end 的健康检查。
    _amp_cfg = t_cfg.get("amp", False)
    if isinstance(_amp_cfg, str):
        _mode = _amp_cfg.strip().lower()
        if _mode in ("fp16", "bf16"):
            use_amp, amp_dtype = True, _mode
        elif _mode in ("false", "none", "off"):
            use_amp, amp_dtype = False, "fp16"
        else:
            raise SystemExit(f"train.amp 不支持 {_amp_cfg!r}（可选 true/false/fp16/bf16）")
    else:
        use_amp, amp_dtype = bool(_amp_cfg), "fp16"

    trainer = Trainer(
        model=model, optimizer=optimizer, loss_fn=loss_fn,
        train_loader=train_loader, val_loader=val_loader, device=device,
        scheduler=scheduler, on_epoch_end=on_epoch_end,
        use_amp=use_amp, amp_dtype=amp_dtype,
        log_interval=int(t_cfg.get("log_interval", 100)),
        val_every=int(t_cfg.get("val_every", 1)),
        val_loss_every=int(t_cfg.get("val_loss_every", 1)),
        log_fn=_log,
        ema_decay=0.0 if quant_enabled else float(t_cfg.get("ema_decay", 0.0)),
        ema_tau=float(t_cfg.get("ema_tau", 2000.0)),
        epoch_offset=start_epoch,
        total_epochs=int(t_cfg.get("epochs", 50)),
        pair_windows=pair_windows,
        sampler=train_sampler,
        channels_last=channels_last,
        grad_clip=float(t_cfg.get("grad_clip", 0.0)),
        on_epoch_start=on_epoch_start,
        supp_fn=supp_fn if supp_enabled else None,
        on_step=on_step_fn,
    )
    # resume 时恢复 EMA 影子权重：否则 EMA 会从「续训起点」重新累积，
    # 之前 epoch 的滑动平均全部丢失。checkpoint 里的 model_ema 是 raw_model
    # （无 "module." 前缀）的 state_dict；EMA shadow 的键来自 DDP 的 named_parameters，
    # 带 "module." 前缀，这里按剥前缀后的名字对齐。
    if args.resume and trainer.ema is not None:
        if ckpt.get("model_ema"):
            trainer.ema.updates = int(ckpt.get("ema_updates", start_epoch * len(train_loader)))
            if "ema_updates" not in ckpt:
                _log(f"legacy EMA update count estimated at {trainer.ema.updates}")
            ema_sd = _strip_module_prefix(ckpt["model_ema"])
            if kd is not None and kd["mode"] == "mutual":
                ema_sd.update(ckpt["peer_model_ema"])
            loaded = 0
            for name, p in trainer.ema.module.named_parameters():
                key = name[len("module."):] if name.startswith("module.") else name
                if p.requires_grad and key in ema_sd:
                    trainer.ema.shadow[name].copy_(ema_sd[key])
                    loaded += 1
            loaded_buf = 0
            for name, b in trainer.ema.module.named_buffers():
                key = name[len("module."):] if name.startswith("module.") else name
                if name in trainer.ema.shadow_buffers and key in ema_sd:
                    trainer.ema.shadow_buffers[name].copy_(ema_sd[key])
                    loaded_buf += 1
            _log(f"resume: EMA shadow 已恢复 {loaded} 个张量, "
                 f"BN running 统计量 {loaded_buf} 个")
        else:
            _log("resume: checkpoint 无 model_ema，EMA 从当前权重重新开始")
    if args.resume:
        if ckpt.get("scaler") and trainer.scaler.is_enabled():
            trainer.scaler.load_state_dict(ckpt["scaler"])
        saved = ckpt.get("rng_states") or []
        if len(saved) == world_size:
            rng = saved[rank]
            torch.set_rng_state(rng["cpu"])
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            if rng.get("cuda") is not None and str(device).startswith("cuda"):
                torch.cuda.set_rng_state(rng["cuda"], device)
    trainer.train(int(t_cfg.get("epochs", 50)) - start_epoch)
    if use_full:
        if selection in best:
            _log(f"selected best_nonoverlap_r4.pt epoch={best['nonoverlap_epoch']+1} R4={best[selection]:.5f}")
        else:
            _log("No eligible nonoverlap checkpoint. Center and F1 checkpoints are diagnostics only.")
    _log(f"best_center_r4={best.get('center_r4')}")
    _log(("diagnostic " if use_full else "") + f"done. best_f1={best.get('f1', float('nan')):.4f} "
         f"best_recall={best.get('recall', float('nan')):.4f} "
         f"best_f1_flyRate={best.get('f1_fly_rate', float('nan'))*100:.2f}% -> "
         f"{out_dir / 'best_f1.pt'} / {out_dir / 'best_r.pt'}")
    if best.get("f1", -1.0) < 0:
        _log("WARNING: 没有任何 epoch 满足 best_max_fly_rate，"
             "best_f1.pt/best_r.pt 未生成；候选见 best_f1_unconstrained.pt")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
