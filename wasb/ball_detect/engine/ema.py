"""模型权重指数滑动平均（EMA），用于稳定验证/推理指标。

用法：每个 step 后 ``ema.update(model)``；保存/评估前 ``ema.apply_shadow()``，
取完权重再 ``ema.restore()`` 恢复训练权重。

**decay warmup**（2026-10-20）：固定 decay=0.999 时，前 ~1000 step 的 EMA 里
仍压着 20%+ 的初始化权重 + 早期轨迹。热启动微调的第一个 epoch 往往在适应新域、
参数移动很大，EMA 平均到一个坏点（实测 ep0 EMA F1=0，而 raw model F1=0.98）。
因此按 Ultralytics 的方式让 decay 从 0 逐渐升到目标值::

    d = decay * (1 - exp(-updates / tau))

前几百步几乎直接跟随当前权重，之后逐渐变平滑。
"""

from __future__ import annotations

import math


class ModelEMA:
    """按参数名维护一份影子权重（requires_grad 参数 + BN running 统计量）。

    2026-12-17 修复：此前只平均参数，不跟踪 BN 的 running_mean/running_var。
    训练后 _validate() 切到 eval 模式，apply_shadow() 后是「EMA 参数 + raw BN
    统计量」的组合，权重漂移后两者失配，某些 epoch 会满屏背景误检
    （recenter run epoch 9/18 实测 EMA eval 均值 0.13 vs train 模式 0.00016）。
    现在把 BatchNorm 的浮点 buffer 与参数一起做同 decay 的 EMA，apply/restore
    时一起切换，保证 eval 模式下统计量与权重匹配。
    """

    def __init__(self, model, decay: float = 0.9999, tau: float = 2000.0):
        self.module = model
        self.decay = float(decay)
        self.tau = max(float(tau), 1.0)
        self.updates = 0
        self.shadow = {}
        self.shadow_buffers = {}
        self.backup = {}
        self.backup_buffers = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.data.clone()
        for name, b in model.named_buffers():
            if self._is_ema_buffer(name, b):
                self.shadow_buffers[name] = b.data.clone()

    @staticmethod
    def _is_ema_buffer(name: str, buf) -> bool:
        # 只跟踪 BN 的 running_mean/running_var；其余 buffer（如 num_batches_tracked、
        # QAT observer 等）不参与 EMA。
        return (buf.is_floating_point()
                and (name.endswith("running_mean") or name.endswith("running_var")))

    def _current_decay(self) -> float:
        # warmup：updates=1 时 d≈0（直接用当前权重），updates>>tau 时 d→decay
        return self.decay * (1.0 - math.exp(-self.updates / self.tau))

    def update(self, model):
        self.updates += 1
        d = self._current_decay()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name].mul_(d).add_(p.data, alpha=1 - d)
        for name, b in model.named_buffers():
            if name in self.shadow_buffers:
                self.shadow_buffers[name].mul_(d).add_(b.data, alpha=1 - d)

    def apply_shadow(self):
        """把 EMA 影子权重（含 BN running 统计量）拷贝进模型（用于保存/评估）。"""
        for name, p in self.module.named_parameters():
            if p.requires_grad:
                self.backup[name] = p.data.clone()
                p.data.copy_(self.shadow[name])
        for name, b in self.module.named_buffers():
            if name in self.shadow_buffers:
                self.backup_buffers[name] = b.data.clone()
                b.data.copy_(self.shadow_buffers[name])

    def restore(self):
        """恢复训练权重与 BN 统计量（apply_shadow 之后调用）。"""
        for name, p in self.module.named_parameters():
            if p.requires_grad:
                p.data.copy_(self.backup[name])
        for name, b in self.module.named_buffers():
            if name in self.backup_buffers:
                b.data.copy_(self.backup_buffers[name])


__all__ = ["ModelEMA"]
