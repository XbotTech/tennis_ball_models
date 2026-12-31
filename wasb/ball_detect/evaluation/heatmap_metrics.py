"""热图球检测评估：TP/TN/FP/FN 分类 + precision/recall/F1/accuracy + 距离误差。

协议与官方 TrackNet / WASB 完全一致：
    - 预测有球 + GT有球 + 球心距离 <= tolerance  -> TP
    - 预测有球 + GT有球 + 距离 > tolerance       -> FP1
    - 预测有球 + GT无球                          -> FP2
    - 预测无球 + GT有球                          -> FN
    - 预测无球 + GT无球                          -> TN

指标：
    precision = TP / (TP + FP1 + FP2)
    recall    = TP / (TP + FN)
    f1        = 2PR / (P + R)
    accuracy  = (TP + TN) / total
    mde       = 命中样本球心距离的均方根（像素）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple


def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return math.sqrt(dx * dx + dy * dy)


@dataclass
class BallMetrics:
    """按帧累计的球检测指标（可复用给任意热图球检测模型）。"""

    tolerance: float = 4.0
    tp: int = 0
    tn: int = 0
    fp1: int = 0
    fp2: int = 0
    fn: int = 0
    sq_errors: list = field(default_factory=list)
    # 统一飞点指标（不区分正负样本）：
    #   有球帧：预测离 GT > fly_thresh；
    #   无球帧：预测离前后 GT 插值轨迹 > fly_thresh。
    # 分母是「可判定的预测数」，无球帧附近没有 GT 可插值的预测计入 fly_unjudged。
    fly_judged: int = 0
    fly_total: int = 0
    fly_vis: int = 0
    fly_neg: int = 0
    fly_unjudged: int = 0

    def add(self, pred_center: Optional[Tuple[float, float]], pred_visible: bool,
            gt_center: Optional[Tuple[float, float]], gt_visible: bool) -> None:
        """累计一帧的预测结果。

        Args:
            pred_center: 预测球心 (x, y)，无球时为 None。
            pred_visible: 预测是否判定有球。
            gt_center: GT 球心 (x, y)。
            gt_visible: GT 球是否可见（visibility >= 1）。
        """
        has_pred = pred_visible and pred_center is not None
        has_gt = gt_visible and gt_center is not None
        if has_gt:
            if has_pred:
                d = _distance(pred_center, gt_center)
                if d <= self.tolerance:
                    self.tp += 1
                    self.sq_errors.append(d * d)
                else:
                    self.fp1 += 1
            else:
                self.fn += 1
        else:
            if has_pred:
                self.fp2 += 1
            else:
                self.tn += 1

    @property
    def fp(self) -> int:
        return self.fp1 + self.fp2

    @property
    def total(self) -> int:
        return self.tp + self.tn + self.fp + self.fn

    @property
    def precision(self) -> float:
        den = self.tp + self.fp
        return self.tp / den if den else 0.0

    @property
    def recall(self) -> float:
        den = self.tp + self.fn
        return self.tp / den if den else 0.0

    def localized_recall(self, radius: float) -> float:
        """Share of all visible targets localized within radius (including FP1 in denominator)."""
        if not 0 <= radius <= self.tolerance:
            raise ValueError("radius exceeds stored match tolerance")
        visible = self.tp + self.fp1 + self.fn
        hits = self.tp if radius == self.tolerance else sum(d <= radius ** 2 for d in self.sq_errors)
        return hits / visible if visible else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def mde(self) -> float:
        """命中样本的平均距离误差（像素，均方根）。"""
        return math.sqrt(sum(self.sq_errors) / len(self.sq_errors)) if self.sq_errors else 0.0

    @property
    def neg_frames(self) -> int:
        """GT 无球帧（负样本）总数。"""
        return self.tn + self.fp2

    @property
    def neg_fp_rate(self) -> float:
        """负样本预测率：无球帧中被预测成球的比例 = FP2 / (TN + FP2)。

        注意：这只是「无球帧上有没有报球」，**不区分是否飞点**；主指标用 fly_rate。
        """
        return self.fp2 / self.neg_frames if self.neg_frames else 0.0

    @property
    def fly_rate(self) -> float:
        """统一飞点率 = fly_total / fly_judged（不区分正负样本）。"""
        return self.fly_total / self.fly_judged if self.fly_judged else 0.0

    def summary(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            **{f"r{r}": self.localized_recall(r) for r in (2, 4) if r <= self.tolerance},
            "f1": self.f1,
            "mde": self.mde,
            "tp": self.tp, "tn": self.tn,
            "fp1": self.fp1, "fp2": self.fp2, "fn": self.fn,
            "neg_frames": self.neg_frames,
            "neg_fp_rate": self.neg_fp_rate,
            "fly_judged": self.fly_judged,
            "fly_total": self.fly_total,
            "fly_vis": self.fly_vis,
            "fly_neg": self.fly_neg,
            "fly_unjudged": self.fly_unjudged,
            "fly_rate": self.fly_rate,
        }


@dataclass
class CandidateMetrics(BallMetrics):
    """One labeled ball per frame. Match every component, credit each GT at most once."""

    top1: BallMetrics = field(init=False)
    candidates: int = 0
    multi_frames: int = 0

    def __post_init__(self):
        self.top1 = BallMetrics(tolerance=self.tolerance)

    def add_candidates(self, points, gt, visible):
        if bool(visible) != (gt is not None):
            raise ValueError("Inconsistent GT visibility")
        if not all(len(p) == 2 and all(map(math.isfinite, p)) for p in points):
            raise ValueError("Invalid candidate coordinates")
        first = points[0] if points else None
        # The nearest point is for scoring only. Never pass it to an inference consumer.
        nearest = min(points, key=lambda p: _distance(p, gt)) if visible and points else first
        super().add(nearest, bool(points), gt, visible)
        self.top1.add(first, bool(points), gt, visible)
        self.candidates += len(points)
        self.multi_frames += int(len(points) > 1)

    @property
    def recall(self):
        return self.localized_recall(self.tolerance)

    def summary(self):
        result = super().summary()
        result.update(matching="all_candidates", candidate_count=self.candidates,
                      multi_frames=self.multi_frames, unmatched_candidates=self.candidates - self.tp,
                      fly_source="top1", top1_tp=self.top1.tp, top1_r4=self.top1.localized_recall(4),
                      top1_r2=self.top1.localized_recall(2))
        for r in (2, 4):
            hits = sum(d <= r*r for d in self.sq_errors)
            result[f"candidate_p{r}"] = hits / max(1, self.candidates)
        return result


def merge_metrics(metrics: list) -> BallMetrics:
    """把多个 :class:`BallMetrics` 合并成一个 —— 等价于「所有帧混在一起重新算」。

    用途：把 g8-10 和 event_test 两个验证集合并，让 ``best_f1.pt`` 按**所有测试样本**
    选，而不是只看其中一个集（2026-10-17 用户要求）。

    合并是严格的：TP/TN/FP1/FP2/FN 相加、``sq_errors`` 拼接，所以合并后的
    precision/recall/F1/MDE 与「把两个集的预测拼起来一次性统计」完全一致 ——
    不是两个集合指标的简单平均。
    """
    if not metrics:
        return BallMetrics()
    multi = isinstance(metrics[0], CandidateMetrics)
    if any(isinstance(m, CandidateMetrics) != multi or m.tolerance != metrics[0].tolerance
           for m in metrics):
        raise ValueError("Cannot merge different matching protocols or tolerances")
    out = (CandidateMetrics if multi else BallMetrics)(tolerance=metrics[0].tolerance)
    if multi:
        out.top1 = merge_metrics([m.top1 for m in metrics])
        out.candidates = sum(m.candidates for m in metrics)
        out.multi_frames = sum(m.multi_frames for m in metrics)
    for m in metrics:
        out.tp += m.tp
        out.tn += m.tn
        out.fp1 += m.fp1
        out.fp2 += m.fp2
        out.fn += m.fn
        out.sq_errors.extend(m.sq_errors)
        out.fly_judged += m.fly_judged
        out.fly_total += m.fly_total
        out.fly_vis += m.fly_vis
        out.fly_neg += m.fly_neg
        out.fly_unjudged += m.fly_unjudged
    return out


__all__ = ["BallMetrics", "CandidateMetrics", "merge_metrics"]
