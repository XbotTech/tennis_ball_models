"""简单训练循环（编排层，不过度设计）。"""

from __future__ import annotations

import inspect
import math
from typing import Callable, Optional

import numpy as np
import torch

from ball_detect.engine.ema import ModelEMA


def sample_mixup(x: torch.Tensor, y: torch.Tensor, alpha: float):
    """样本级 mixup（TrackNetV3 同款：lamb 取 [0.5, 1)）。"""
    b = x.size(0)
    lamb = np.random.beta(alpha, alpha, size=b)
    lamb = np.maximum(lamb, 1 - lamb)
    lamb = torch.from_numpy(lamb).float().to(x.device).view(b, 1, 1, 1)
    idx = torch.randperm(b, device=x.device)
    return x * lamb + x[idx] * (1 - lamb), y * lamb + y[idx] * (1 - lamb)


class Trainer:
    """极简训练器：train/val 循环 + 每 epoch 一个回调点。

    ``on_epoch_end(trainer, epoch, train_loss, val_metrics)`` 由外部注入，
    负责 checkpoint / 日志 / 指标写盘，训练器本身不关心这些细节。
    """

    def __init__(self, model, optimizer, loss_fn, train_loader,
                 val_loader=None, device=None, mixup_alpha: float = -1.0,
                 scheduler=None, on_epoch_end: Optional[Callable] = None,
                 use_amp: bool = False, amp_dtype: str = "fp16", log_interval: int = 0,
                 val_every: int = 1, log_fn: Optional[Callable] = None,
                 ema_decay: float = 0.0, epoch_offset: int = 0,
                 total_epochs: int = 0, pair_windows: bool = False,
                 sampler=None, channels_last: bool = False,
                 grad_clip: float = 0.0,
                 on_epoch_start: Optional[Callable] = None,
                 ema_tau: float = 2000.0,
                 supp_fn: Optional[Callable] = None,
                 on_step: Optional[Callable] = None,
                 val_loss_every: int = 1):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        # loss_fn 若显式声明了 x 参数，就把输入帧一并传入（用于 motion-aware
        # 的逐像素背景权重等需要输入侧信息的损失）。其余脚本的 loss_fn 不受影响。
        try:
            self._loss_accepts_x = "x" in inspect.signature(loss_fn).parameters
        except (TypeError, ValueError):
            self._loss_accepts_x = False
        self.supp_fn = supp_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mixup_alpha = mixup_alpha
        self.scheduler = scheduler
        self.on_epoch_end = on_epoch_end
        self.use_amp = use_amp
        # 训练精度：fp16（省显存、最快）或 bf16（指数位同 fp32，不会溢出）。
        # QAT 下 fake-quant 要算 round(x/scale)，fp16 在 scale 极小时可能溢出，
        # 因此 train_wasb 会在每轮结束检查 observer 的 scale 是否有限。
        self.amp_dtype = str(amp_dtype).lower()
        if self.amp_dtype not in ("fp16", "bf16"):
            raise ValueError(f"amp_dtype 只支持 fp16/bf16，得到 {amp_dtype!r}")
        self._amp_torch_dtype = (torch.float16 if self.amp_dtype == "fp16"
                                 else torch.bfloat16)
        self.log_interval = log_interval  # 每 N 个 batch 打印一次中间 loss（0=不打印）
        self.val_every = max(1, int(val_every))  # 每 N 个 epoch 跑一次验证
        self.val_loss_every = int(val_loss_every)
        if self.val_loss_every < 1:
            raise ValueError("val_loss_every must be positive")
        self.log_fn = log_fn or print
        self._device_type = "cuda" if str(self.device).startswith("cuda") else "cpu"
        # GradScaler 只对 fp16 必要；bf16 指数范围足够大，开了反而多一层开销
        self._use_scaler = bool(use_amp) and self.amp_dtype == "fp16"
        self.scaler = torch.amp.GradScaler(self._device_type, enabled=self._use_scaler)
        self.ema = (ModelEMA(model, decay=ema_decay, tau=ema_tau)
                    if ema_decay > 0 else None)
        self.epoch_offset = epoch_offset
        self.total_epochs = total_epochs
        self.current_epoch = epoch_offset
        # early stopping：由 on_epoch_end 置位，train() 在每个 epoch 结束后检查
        self.should_stop = False
        # 双窗口模式：数据集返回 (x_cur, x_prev, y)，一次前向两批样本
        self.pair_windows = bool(pair_windows)
        # DDP 的 DistributedSampler：每个 epoch 要重新 set_epoch 才会重新洗牌
        self.sampler = sampler
        # 模型权重是 channels_last 时，输入张量要同样转换（仅影响内存布局）
        self.channels_last = channels_last
        # 梯度裁剪（0=关闭）。辅助损失（smooth/consistency）在早期容易给出
        # 远大于 wbce 的梯度，裁剪是防发散的最后一道保险。
        self.grad_clip = float(grad_clip)
        # 每个 epoch 开始时回调（用于按 epoch 启停辅助损失，如 smooth warmup）
        self.on_epoch_start = on_epoch_start
        # 每个 optimizer step 之后回调（QAT 用它推进 fake-quant milestones）
        self.on_step = on_step

    def _move(self, t):
        """张量转 float 并搬到 device；元组/列表递归处理（供 SimCC 等多目标头）。"""
        if isinstance(t, (tuple, list)):
            return type(t)(self._move(v) for v in t)
        # non_blocking 配合 DataLoader 的 pin_memory：否则每批 x/y 各 ~42MB 的
        # H2D 是同步 pageable 拷贝，验证阶段实测会慢一倍以上。
        t = t.float().to(self.device, non_blocking=True)
        if self.channels_last and t.dim() == 4:
            t = t.contiguous(memory_format=torch.channels_last)
        return t

    def _train_epoch(self) -> float:
        self.model.train()
        losses = []
        supps = []
        total = len(self.train_loader)
        for bi, batch in enumerate(self.train_loader, 1):
            if self.pair_windows:
                if self.mixup_alpha > 0:
                    raise RuntimeError("pair_windows 模式与 mixup 不能同时启用")
                x_cur, x_prev, y = batch
                x_cur = self._move(x_cur)
                x_prev = self._move(x_prev)
                y = self._move(y)
                self.optimizer.zero_grad()
                with torch.autocast(device_type=self._device_type,
                                    dtype=self._amp_torch_dtype,
                                    enabled=self.use_amp):
                    pred = self.model(torch.cat([x_cur, x_prev], dim=0))
                    n = x_cur.shape[0]
                    if self._loss_accepts_x:
                        loss = self.loss_fn(pred[:n], y, pred_prev=pred[n:], x=x_cur)
                    else:
                        loss = self.loss_fn(pred[:n], y, pred[n:])
                    if self.supp_fn is not None:
                        supp_val = self.supp_fn(pred[:n], x_cur, y)
                        loss = loss + supp_val
                        supps.append(float(supp_val.detach()))
            else:
                x, y, *_ = batch
                x = self._move(x)
                y = self._move(y)
                if self.mixup_alpha > 0 and isinstance(y, torch.Tensor):
                    x, y = sample_mixup(x, y, self.mixup_alpha)
                self.optimizer.zero_grad()
                with torch.autocast(device_type=self._device_type,
                                    dtype=self._amp_torch_dtype,
                                    enabled=self.use_amp):
                    pred = self.model(x)
                    loss = (self.loss_fn(pred, y, x=x) if self._loss_accepts_x
                            else self.loss_fn(pred, y))
                    if self.supp_fn is not None:
                        supp_val = self.supp_fn(pred, x, y)
                        loss = loss + supp_val
                        supps.append(float(supp_val.detach()))
            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                # AMP 下必须先 unscale 再裁剪（GradScaler 会记住已 unscale，
                # 后续 step 不会重复处理）
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                               self.grad_clip)
            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            stepped = self.scaler.get_scale() >= old_scale
            if stepped and self.ema is not None:
                self.ema.update(self.model)
            if stepped and self.on_step is not None:
                self.on_step()
            lv = float(loss.item())
            if not math.isfinite(lv):
                # GradScaler 会检测到 inf/nan 梯度并跳过这一步；这里只做告警，
                # 且不把 nan 计入 epoch 平均，便于早点发现发散。
                self.log_fn(f"  WARNING: non-finite loss at batch {bi}/{total}")
            else:
                losses.append(lv)
            if self.log_interval and (bi % self.log_interval == 0 or bi == total):
                avg = float(np.mean(losses))
                lr = self.optimizer.param_groups[0]["lr"]
                # 显示用 1 基（0-based 的 current_epoch 不变）：最后一轮显示 epoch 20/20
                ep = (f"epoch {self.current_epoch + 1}/{self.total_epochs}"
                      if self.total_epochs else f"epoch {self.current_epoch + 1}")
                supp_msg = (f" | supp {np.mean(supps):.5f}" if supps else "")
                self.log_fn(f"  {ep} | batch {bi}/{total} | loss {loss.item():.5f} "
                            f"avg {avg:.5f}{supp_msg} lr {lr:.2e}")
        self.last_supp_loss = float(np.mean(supps)) if supps else 0.0
        return float(np.mean(losses)) if losses else 0.0

    def _validate(self) -> Optional[dict]:
        if self.val_loader is None:
            return None
        self.model.eval()
        # 按**样本数**加权，而不是对每个 batch 的均值再取平均：
        # 最后一个不满 batch 若直接平均会被过度加权，导致 val_loss 随 eval_batch 变化。
        total_loss = 0.0
        total_n = 0
        with torch.no_grad():
            for x, y, *_ in self.val_loader:
                x = self._move(x)
                y = self._move(y)
                n = x.shape[0]
                total_loss += float(self.loss_fn(self.model(x), y).item()) * n
                total_n += n
        return {"val_loss": total_loss / total_n if total_n else 0.0}

    def train(self, epochs: int):
        for epoch in range(epochs):
            self.current_epoch = self.epoch_offset + epoch
            if self.sampler is not None:
                # 用全局 epoch 号，resume 后也能得到不同的打乱顺序
                self.sampler.set_epoch(self.current_epoch)
            if self.on_epoch_start is not None:
                self.on_epoch_start(self.current_epoch)
            train_loss = self._train_epoch()
            # 每 val_every 个 epoch 验证一次；最后一个 epoch 始终验证，确保有最终结果
            # Also set on nonzero ranks, which have no validation loader.
            self.eval_due = (self.current_epoch + 1) % self.val_every == 0 or epoch == epochs - 1
            # Diagnostic loss only. Do not change EMA evaluation, early stop or checkpoint cadence.
            loss_due = (self.current_epoch + 1) % self.val_loss_every == 0 or epoch == epochs - 1
            do_val = self.val_loader is not None and self.eval_due and loss_due
            val_metrics = self._validate() if do_val else None
            if self.scheduler is not None:
                self.scheduler.step()
            if self.on_epoch_end is not None:
                self.on_epoch_end(self, epoch, train_loss, val_metrics)
            if self.should_stop:
                self.log_fn(f"  early stop at epoch {self.current_epoch + 1}")
                break
        return self.model


__all__ = ["Trainer", "sample_mixup"]
