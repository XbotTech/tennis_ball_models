"""online 球跟踪器：距离过滤 + 运动外推预测 + 取最高分（单球）。

复刻 WASB 官方 online tracker（src/trackers/online.py），供评估与视频推理共用。
与官方的差异仅在接口：update 返回 (xy, visi) 元组（ball_detect 内部约定），
官方返回 dict；其余逻辑（Track / predict / _select_not_too_far / _compute_quality）一致。
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Tuple

import numpy as np


class Track:
    """按帧存储球心轨迹，支持用最近 3 帧做速度+加速度外推预测下一帧位置。"""

    def __init__(self):
        self._xy_dict = {}
        self._score_dict = {}
        self._visi_dict = {}

    def add(self, fid: int, x: float, y: float, visi: bool, score: float):
        self._xy_dict[fid] = np.array([x, y])
        self._visi_dict[fid] = visi
        self._score_dict[fid] = score

    def is_visible(self, fid: int) -> bool:
        return fid in self._visi_dict and self._visi_dict[fid]

    def xy(self, fid: int) -> np.ndarray:
        return self._xy_dict[fid]

    def predict(self, last_fid: int) -> Optional[np.ndarray]:
        """速度 + 加速度外推：用最近 3 帧预测下一帧球心；帧不足返回 None。"""
        fid1, fid2, fid3 = last_fid, last_fid - 1, last_fid - 2
        if self.is_visible(fid1) and self.is_visible(fid2) and self.is_visible(fid3):
            xy1 = self._xy_dict[fid1]
            xy2 = self._xy_dict[fid2]
            xy3 = self._xy_dict[fid3]
            acc = (xy1 - xy2) - (xy2 - xy3)      # 加速度
            vel = (xy1 - xy2) + acc               # 速度
            return xy1 + vel + acc / 2            # 预测位置
        return None


class Kalman2D:
    """2D 匀速模型 Kalman：状态 [x, y, vx, vy]，用于预测下一帧球的位置。

    q 是过程噪声（加速度）标准差，控制"允许轨迹多快改变方向"；r 是观测噪声。
    丢帧时只 predict、不 update，P 会自然变大，门限随之变宽。
    """

    def __init__(self, q: float = 20.0, r: float = 4.0, init_var: float = 100.0):
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1],
                           [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        q2 = float(q) ** 2
        self.Q = q2 * np.array([[0.25, 0, 0.5, 0], [0, 0.25, 0, 0.5],
                                [0.5, 0, 1, 0], [0, 0.5, 0, 1]],
                               dtype=np.float64)
        self.R = np.eye(2, dtype=np.float64) * (float(r) ** 2)
        self.init_var = float(init_var)
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None

    def init(self, z):
        self.x = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([self.init_var, self.init_var, 1e4, 1e4])

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].copy()

    def _S(self) -> np.ndarray:
        return self.H @ self.P @ self.H.T + self.R

    def m2(self, z) -> float:
        S = self._S()
        d = np.asarray(z, dtype=np.float64) - self.x[:2]
        return float(d @ np.linalg.solve(S, d))

    def update(self, z):
        S = self._S()
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = np.asarray(z, dtype=np.float64) - self.x[:2]
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P


class OnlineTracker:
    """逐帧喂入候选 dets（list[{"xy": (x, y), "score": float}]），返回当前帧球心。

    dets 由 :func:`ball_detect.models.postprocessors.decode.decode_concomp` 产出。
    切 clip 时调用 :meth:`refresh` 重置状态。

    **静止候选抑制**（``static_suppress``，默认开）：网前场地上常常躺着几颗
    不动的球，它们的 peak/面积和活球几乎一样，只靠单帧打分分不开。这里记录
    最近 ``static_window`` 帧的**原始候选位置**；某个候选在 ``static_radius``
    内出现过至少 ``static_min_hits`` 帧，就判为静止。选点时只要池子里还有
    非静止候选，就把静止候选丢掉；如果全是静止（球真的停下来了），照常选。

    判据用的是「位置在图像坐标里长期重复」，不是逐帧速度或光流 —— 小球的
    检测质心会抖/漂，瞬时速度不可靠；而活球扫过多个位置，30 帧内凑不满
    18 次同点出现。

    ``score`` 是排序质量（见 decode.py），``mass/peak`` 供绝对阈值用：
    ``reacquire_min_score`` / ``score_override.override_min_sel`` 仍按旧口径
    的 mass 解释（没有 mass 的点解码退回 score）。
    """

    def __init__(self, max_disp: float = 300.0, predict_reacquire: bool = False,
                 max_coast: int = 2, motion_prior: bool = False,
                 motion_k: float = 1.5, motion_r0: float = 50.0,
                 motion_rmin: float = 50.0, motion_rmax: float = 250.0,
                 motion_alpha: float = 0.3,
                 bg_bin: float = 16.0, bg_min_count: int = 8,
                 bg_min_dist: float = 50.0, frame_size: Optional[tuple] = None,
                 direction_gate: bool = False,
                 direction_max_miss: int = 3,
                 direction_cross_min: float = 20.0,
                 direction_cross_k: float = 0.75,
                 select_mode: str = "default",
                 exit_band_frac: float = 0.15,
                 exit_wait_frames: int = 60,
                 score_override: bool = False,
                 override_ratio: float = 1.5,
                 override_min_sel: float = 10.0,
                 use_kalman: bool = False,
                 kalman_q: float = 20.0,
                 kalman_r: float = 4.0,
                 kalman_gate: float = 9.21,
                 kf_strict: bool = False,
                 dir_weight_along: float = 0.0,
                 dir_weight_cross: float = 0.0,
                 dir_along_k: float = 1.5,
                 dir_along_margin: float = 50.0,
                 dir_cross_k: float = 0.5,
                 dir_cross_margin: float = 20.0,
                 reacquire_min_score: float = 5.0,
                 static_suppress: bool = True,
                 static_window: int = 30,
                 static_radius: float = 8.0,
                 static_min_hits: int = 18):
        self.max_disp = max_disp
        # (w, h)，原图坐标；用于识别"球已出画面"。None 时保持旧的纯预测行为。
        self.frame_size = tuple(frame_size) if frame_size else None
        # 方向门限（实验开关，默认关）：正常帧除距离门限外，再用最近速度方向
        # 限制"横向偏移"。球可以沿运动方向加速/反弹，但不应该突然横着跳。
        self.direction_gate = bool(direction_gate)
        self.direction_max_miss = int(direction_max_miss)
        self.direction_cross_min = float(direction_cross_min)
        self.direction_cross_k = float(direction_cross_k)
        # 候选选择方式（实验开关）：
        #   default: 无 motion_prior 时取质量最大，有 motion_prior 时用混合分
        #   mass   : 质量最大（官方逻辑）
        #   nearest: 门限内离上一帧/预测点最近
        #   mixed  : mass/mmx - alpha*dist/radius
        if select_mode not in ("default", "mass", "nearest", "mixed"):
            raise ValueError(f"unknown select_mode: {select_mode}")
        self.select_mode = select_mode
        # 出画面后的重捕约束：只接受同一侧边缘附近的回场候选；
        # 超过 exit_wait_frames 仍没有，才放开全局（防止永久丢球）。
        self.exit_band_frac = float(exit_band_frac)
        self.exit_wait_frames = int(exit_wait_frames)
        # 高分覆盖（实验开关）：门限内选中的分很低、而画面里有明显更高分的
        # 候选时，切到高分候选。用于"跟错了一个低分假目标，真球重新出现"的场景。
        self.score_override = bool(score_override)
        self.override_ratio = float(override_ratio)
        self.override_min_sel = float(override_min_sel)
        # Kalman 门限（实验开关）：用 [x,y,vx,vy] 的状态预测 + 马氏距离门限。
        self.use_kalman = bool(use_kalman)
        self.kf_strict = bool(kf_strict)
        self.kalman_gate = float(kalman_gate)
        self._kf_q = float(kalman_q)
        self._kf_r = float(kalman_r)
        self._kf = Kalman2D(self._kf_q, self._kf_r) if self.use_kalman else None
        self._kf_m2 = {}
        # 方向加权惩罚（软约束）：候选相对"预测点 + 运动方向"的沿轴/横向偏离，
        # 归一化后按权重扣分。0 = 关闭。
        self.dir_weight_along = float(dir_weight_along)
        self.dir_weight_cross = float(dir_weight_cross)
        self.dir_along_k = float(dir_along_k)
        self.dir_along_margin = float(dir_along_margin)
        self.dir_cross_k = float(dir_cross_k)
        self.dir_cross_margin = float(dir_cross_margin)
        # 重捕最低分：长时间丢失后，低分噪声（<5）不允许重新起轨；
        # 正常连续帧不受影响。单位是 det["mass"]（官方质量总和），
        # 点解码没有 mass 时退回 score。
        self.reacquire_min_score = float(reacquire_min_score)
        # 静止候选抑制：位置在最近 window 帧内、radius 内命中 >= min_hits 帧。
        self.static_suppress = bool(static_suppress)
        self.static_window = int(static_window)
        self.static_radius = float(static_radius)
        self.static_min_hits = int(static_min_hits)
        self._cand_hist = deque()     # [(fid, [(x, y), ...]), ...]
        self._static_ids = {}         # id(det) -> bool（每帧重建）
        self._last_selected_static = False
        self._last_best_det = None
        self._fid = 0
        self._track = Track()
        # 预测重捕（默认关闭，保持官方行为）：
        #   正常帧仍用上一帧点做门限；丢帧后 1~max_coast 帧改用最近 3 个
        #   有效点的速度+加速度外推位置做门限；超过 max_coast 帧则去掉门限、
        #   按质量全局重捕，避免预测发散后永久丢球。
        self.predict_reacquire = bool(predict_reacquire)
        self.max_coast = int(max_coast)
        self._miss = 0
        self._recent: List[Tuple[int, np.ndarray]] = []

        # 运动先验（motion_prior）：正常帧也用运动外推位置做门限，且门限半径
        # 随最近速度自适应；选点时扣除"离预测点距离"的惩罚。用于挡掉
        # "球突然飞到墙上静止亮斑"这类不符合运动连续性的候选。
        self.motion_prior = bool(motion_prior)
        self.motion_k = float(motion_k)
        self.motion_r0 = float(motion_r0)
        self.motion_rmin = float(motion_rmin)
        self.motion_rmax = float(motion_rmax)
        self.motion_alpha = float(motion_alpha)
        # 证据式静态候选抑制：某个候选反复出现、且出现时球在别处（>bg_min_dist），
        # 累计 bg_min_count 次后把该位置加入黑名单。只统计"没被选中的候选"，
        # 所以远端慢球自身不会被误杀。
        self.bg_bin = float(bg_bin)
        self.bg_min_count = int(bg_min_count)
        self.bg_min_dist = float(bg_min_dist)
        self._bg_counts: dict = {}
        self._blacklist: List[np.ndarray] = []

    @staticmethod
    def _evidence(det) -> float:
        """绝对阈值用的质量：优先 mass（旧口径），点解码退回 score。"""
        return float(det.get("mass", det["score"]))

    def _update_static_flags(self, fi: int, dets) -> None:
        """把本帧原始候选加入历史，并标记哪些候选是静止的。

        用所有原始候选（不管有没有被选中）建立"图像坐标占用历史"：网前的
        静止球每帧都在同一位置出现，活球会扫过不同位置。单帧检测质心抖动
        几 px 不影响 —— 判据是窗口内的命中次数，不是逐帧位移。
        """
        self._static_ids = {}
        if not self.static_suppress:
            return
        self._cand_hist.append((fi, [tuple(d["xy"]) for d in dets]))
        while self._cand_hist and self._cand_hist[0][0] < fi - self.static_window:
            self._cand_hist.popleft()
        r2 = self.static_radius ** 2
        for d in dets:
            px, py = d["xy"]
            hits = 0
            for fid, pts in self._cand_hist:
                if fid == fi:
                    continue
                for qx, qy in pts:
                    dx, dy = px - qx, py - qy
                    if dx * dx + dy * dy <= r2:
                        hits += 1
                        break
            self._static_ids[id(d)] = hits >= self.static_min_hits

    def _is_static(self, det) -> bool:
        return bool(self._static_ids.get(id(det), False))

    def _prefer_moving(self, dets):
        """有非静止候选时丢掉静止候选；全是静止则原样返回（球真的停了）。"""
        if not self.static_suppress or not dets:
            return dets
        moving = [d for d in dets if not self._is_static(d)]
        return moving or dets

    def _predict_next(self) -> Optional[np.ndarray]:
        """用最近 3 个有效点外推下一帧位置（与 Track.predict 同公式）。"""
        if len(self._recent) < 3:
            return None
        p1, p2, p3 = self._recent[-1][1], self._recent[-2][1], self._recent[-3][1]
        acc = (p1 - p2) - (p2 - p3)
        vel = (p1 - p2) + acc
        return p1 + vel + acc / 2

    def _recent_speed(self) -> float:
        """最近几帧的有效点速度中位数（px/帧）。"""
        if len(self._recent) < 2:
            return 0.0
        speeds = []
        for (f1, p1), (f2, p2) in zip(self._recent, self._recent[1:]):
            df = max(1, f2 - f1)
            speeds.append(float(np.linalg.norm(p2 - p1) / df))
        return float(np.median(speeds)) if speeds else 0.0

    def _motion_radius(self) -> float:
        r = self.motion_k * self._recent_speed() + self.motion_r0
        return float(min(self.motion_rmax, max(self.motion_rmin, r)))

    def _velocity(self) -> Optional[np.ndarray]:
        """最近两个有效点的速度（px/帧）。"""
        if len(self._recent) < 2:
            return None
        (f1, p1), (f2, p2) = self._recent[-2], self._recent[-1]
        return (p2 - p1) / max(1, f2 - f1)

    def _dir_ok(self, xy, ref, v) -> bool:
        """方向门限：候选相对 ref 的横向偏移不能超过阈值。

        沿运动方向不限制（允许加速、落地反弹改变沿轴分量），只拦
        "球还在往左上飞，点却突然横跳到右下"这类不符合连续性的候选。
        阈值随速度线性放宽，高速时容忍更大的曲率。
        """
        speed = float(np.linalg.norm(v))
        if speed < 2.0:
            return True
        u = v / speed
        d = np.asarray(xy, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
        cross = abs(d[0] * u[1] - d[1] * u[0])
        r_cross = max(self.direction_cross_min,
                      self.direction_cross_k * speed + 10.0)
        return cross <= r_cross

    def _outside(self, xy) -> bool:
        """点是否已出画面。"""
        if self.frame_size is None:
            return False
        w, h = self.frame_size
        return not (0 <= xy[0] < w and 0 <= xy[1] < h)

    def _near_border(self, xy, margin_frac: float = 0.03) -> bool:
        """离画面边缘过近（按短边 3% 折算）。"""
        if self.frame_size is None:
            return False
        w, h = self.frame_size
        m = margin_frac * min(w, h)
        return xy[0] < m or xy[0] > w - m or xy[1] < m or xy[1] > h - m

    def _last_visible(self) -> Optional[Tuple[int, np.ndarray]]:
        for fid in range(self._fid - 1, max(-1, self._fid - 60), -1):
            if self._track.is_visible(fid):
                return fid, self._track.xy(fid)
        return None

    def _exit_edge(self, pred=None) -> Optional[str]:
        """球从哪条边出画面：预测点出界方向优先，否则看最后可见点是否贴边。"""
        if self.frame_size is None:
            return None
        w, h = self.frame_size
        if pred is None:
            pred = self._predict_next()
        if pred is not None and self._outside(pred):
            if pred[0] < 0:
                return "left"
            if pred[0] >= w:
                return "right"
            if pred[1] < 0:
                return "top"
            return "bottom"
        last = self._last_visible()
        if last is None:
            return None
        x, y = last[1]
        dists = {"left": x, "right": w - 1 - x, "top": y, "bottom": h - 1 - y}
        edge = min(dists, key=dists.get)
        margin = 0.03 * (w if edge in ("left", "right") else h)
        return edge if dists[edge] <= margin else None

    def _gate(self) -> Tuple[Optional[np.ndarray], float]:
        """返回 (门限中心, 门限半径)；中心 None 表示不设门限。"""
        prev_visible = self._fid > 0 and self._track.is_visible(self._fid - 1)
        if prev_visible:
            # 上一帧锁在静止球上：motion_prior 的半径会随速度缩到 rmin（默认 50px），
            # 200px 外的真球根本进不了池子。强制用 max_disp 给它一次重捕机会。
            if self.static_suppress and self._last_selected_static:
                return self._track.xy(self._fid - 1), self.max_disp
            # 正常帧用上一帧点做中心（外推只在丢帧后用，避免快速球外推过头）
            radius = self._motion_radius() if self.motion_prior else self.max_disp
            return self._track.xy(self._fid - 1), radius
        if (self.predict_reacquire or self.motion_prior) and self._miss <= self.max_coast:
            pred = self._predict_next()
            last = self._last_visible()
            # 球已出画面（最后可见点贴边 / 预测点出界）：不要沿原方向继续等，
            # 球只可能从边缘反向回场，直接回退到"最后可见点 + 固定 max_disp"。
            exiting = False
            if last is not None:
                exiting = self._near_border(last[1]) or (
                    pred is not None and self._outside(pred))
            if pred is not None and not exiting:
                radius = self._motion_radius() if self.motion_prior else self.max_disp
                return pred, radius
        if self.motion_prior or self.predict_reacquire:
            # 长时间丢帧：不要完全放开（会把远处假 blob 当重捕结果），
            # 回退到"最后可见点 + 固定 max_disp"。
            last = self._last_visible()
            if last is not None:
                return last[1], self.max_disp
        return None, self.max_disp

    def _compute_quality(self, xy1, xy2, xy3) -> float:
        """候选离运动外推预测位置越近，质量分越高（负距离）。"""
        return -np.linalg.norm(xy1 - xy2)

    def _select_best(self, frame_dets):
        """检测分 + 质量分，取最高分候选。"""
        best_score = -np.inf
        visi = False
        x, y = -np.inf, -np.inf
        best_det = None

        # 注意：官方此处硬编码 None，未实际调用 _track.predict()（疑似官方遗留）。
        # 如需启用运动外推的质量分，改成 self._track.predict(self._fid - 1) 即可。
        xy_pred = None

        for det in frame_dets:
            score = det["score"]
            if xy_pred is not None:
                score += self._compute_quality(xy_pred, det["xy"], self._track.xy(self._fid - 1))
            if score > best_score:
                best_score = score
                x, y = det["xy"]
                visi = True
                best_det = det
        self._last_best_det = best_det
        return x, y, visi, best_score

    def update(self, dets) -> Tuple[Optional[Tuple[float, float]], bool]:
        fi = self._fid
        raw_dets = dets
        # 先基于本帧**原始候选**更新静止占用历史，再做黑名单/门限过滤。
        self._update_static_flags(fi, raw_dets)
        if self.motion_prior and self._blacklist:
            dets = [d for d in dets
                    if not any(np.linalg.norm(np.array(d["xy"]) - b) < self.bg_bin
                               for b in self._blacklist)]
        dir_ref = self._recent[-1][1] if self._recent else None
        dir_v = self._velocity() if self.direction_gate else None
        use_dir = (self.direction_gate and self._kf is None
                   and dir_ref is not None
                   and dir_v is not None and self._miss <= self.max_coast)

        kf_pred = None
        self._kf_m2 = {}
        if self._kf is not None and self._kf.x is not None:
            kf_pred = self._kf.predict()
            gated = []
            for d in dets:
                m2 = self._kf.m2(d["xy"])
                if m2 <= self.kalman_gate:
                    gated.append(d)
                    self._kf_m2[id(d)] = m2
            if gated:
                center, radius, pool = kf_pred, self.max_disp, gated
            else:
                center, radius, pool = kf_pred, self.max_disp, []
        else:
            center, radius = self._gate()
            if center is None:
                pool = dets
            else:
                pool = [d for d in dets
                        if np.linalg.norm(np.array(d["xy"]) - center) < radius]
        if use_dir:
            pool = [d for d in pool if self._dir_ok(d["xy"], dir_ref, dir_v)]
        # 静止球抑制：池子里有活球时，绝不选网前躺着不动的球。
        pool = self._prefer_moving(pool)
        # 门限过紧时（例如落点后方向突变），回退到"最近可见点 + 固定 max_disp"
        # 再试一次：优先上一帧，否则向历史最多回溯 60 帧。
        skip_anchor = (self.use_kalman and self.kf_strict
                       and kf_pred is not None)
        if not pool and not skip_anchor and (self.motion_prior or self.predict_reacquire):
            for fid in range(self._fid - 1, max(-1, self._fid - 60), -1):
                if self._track.is_visible(fid):
                    anchor = self._track.xy(fid)
                    cand = [d for d in dets
                            if np.linalg.norm(np.array(d["xy"]) - anchor)
                            < self.max_disp]
                    cand = self._prefer_moving(cand)
                    if cand and use_dir:
                        cand = [d for d in cand
                                if self._dir_ok(d["xy"], dir_ref, dir_v)]
                    if cand and self._miss > 0:
                        cand = [d for d in cand
                                if self._evidence(d)
                                >= self.reacquire_min_score]
                    if cand:
                        center, radius, pool = anchor, self.max_disp, cand
                    break
        # 仍然没有候选且已超出 coast 期：说明球在遮挡期间变向/走远。
        # 若判定了出画面的边，只接受同侧边缘附近的回场候选（球只可能从
        # 原方向回来），否则才放开全局，避免重捕到画面另一侧的假点。
        if (not pool and (self.motion_prior or self.predict_reacquire)
                and self._miss > self.max_coast):
            edge = self._exit_edge(kf_pred)
            if edge is not None and self._miss <= self.exit_wait_frames:
                w, h = self.frame_size
                # 等得越久，回场点可能已经离边缘更远：带宽随丢帧数放宽
                b = min(0.5, self.exit_band_frac
                        + 0.05 * max(0, self._miss - self.max_coast))

                def _near_edge(d):
                    x, y = d["xy"]
                    if edge == "left":
                        return x <= b * w
                    if edge == "right":
                        return x >= (1.0 - b) * w
                    if edge == "top":
                        return y <= b * h
                    return y >= (1.0 - b) * h

                pool = [d for d in dets if _near_edge(d)]
                pool = self._prefer_moving(pool)
                pool = [d for d in pool if self._evidence(d)
                        >= self.reacquire_min_score]
                center, radius = None, self.max_disp
            else:
                center, radius = None, self.max_disp
                pool = self._prefer_moving(dets)
                pool = [d for d in pool if self._evidence(d)
                        >= self.reacquire_min_score]

        def _dist_norm(d):
            """候选的归一化距离：Kalman 用马氏距离/门限，其余用欧氏/半径。"""
            m2 = self._kf_m2.get(id(d))
            if m2 is not None:
                return float(m2) / max(self.kalman_gate, 1e-6)
            return (float(np.linalg.norm(np.array(d["xy"]) - center))
                    / max(radius, 1e-6))

        # 方向加权惩罚的参考：KF 预测点优先；否则用 3 点外推
        dir_v = self._velocity()
        dir_ref = None
        if kf_pred is not None and self._kf is not None:
            dir_ref = np.asarray(kf_pred, dtype=np.float64)
            dir_v = self._kf.x[2:4].copy()
        elif dir_v is not None:
            pp = self._predict_next()
            if pp is not None:
                dir_ref = np.asarray(pp, dtype=np.float64)
            elif center is not None:
                dir_ref = np.asarray(center, dtype=np.float64) + dir_v

        def _dir_pen(d):
            """候选相对预测点的 along/cross 偏离，按速度尺度归一化后加权。"""
            if dir_ref is None or dir_v is None:
                return 0.0
            speed = float(np.linalg.norm(dir_v))
            if speed < 2.0:
                return 0.0
            u = dir_v / speed
            dv = np.asarray(d["xy"], dtype=np.float64) - dir_ref
            along = float(dv[0] * u[0] + dv[1] * u[1])
            cross = abs(float(dv[0] * u[1] - dv[1] * u[0]))
            alim = max(1e-6, self.dir_along_k * speed + self.dir_along_margin)
            clim = max(1e-6, self.dir_cross_k * speed + self.dir_cross_margin)
            pen = 0.0
            if self.dir_weight_along:
                pen += self.dir_weight_along * (along / alim) ** 2
            if self.dir_weight_cross:
                pen += self.dir_weight_cross * (cross / clim) ** 2
            return float(pen)

        mode = self.select_mode
        if mode == "default":
            mode = "mixed" if self.motion_prior else "mass"
        self._last_best_det = None
        if not pool:
            x, y, visi, score = -np.inf, -np.inf, False, -np.inf
        elif center is None:
            # 没有门限中心：nearest/mixed 没有参照，退回质量最大
            x, y, visi, score = self._select_best(pool)
        elif mode == "nearest":
            # 门限内取离中心（上一帧点/预测点）最近的候选；同距离取质量大的
            best = min(pool, key=lambda d: (_dist_norm(d) + _dir_pen(d),
                                            -float(d["score"])))
            x, y = best["xy"]
            visi, score = True, best["score"]
            self._last_best_det = best
        elif mode == "mixed":
            # 质量归一化 - α * 归一化距离 - 方向偏离加权
            mmax = max(float(d["score"]) for d in pool)
            def _motion_score(d):
                mass_term = (float(d["score"]) / mmax) if mmax > 0 else 0.0
                return (mass_term - self.motion_alpha * _dist_norm(d)
                        - _dir_pen(d))
            best = max(pool, key=_motion_score)
            x, y = best["xy"]
            visi, score = True, best["score"]
            self._last_best_det = best
        else:  # mass
            x, y, visi, score = self._select_best(pool)

        # 高分覆盖：当前选择分数很低，而画面里存在明显更高分的候选 -> 切换。
        # 典型场景：跟错了一个平滑移动的低分假目标，真球重新出现（video4 f714）。
        # 绝对阈值沿用旧口径的 mass；候选里同样优先活球，避免切到静止球。
        if (self.score_override and visi and self._miss <= self.max_coast
                and self._last_best_det is not None
                and self._evidence(self._last_best_det) < self.override_min_sel
                and dets):
            cand = self._prefer_moving(dets)
            gbest = max(cand, key=self._evidence)
            if self._evidence(gbest) >= self.override_ratio * self._evidence(
                    self._last_best_det):
                x, y = gbest["xy"]
                score = gbest["score"]
                visi = True
                self._last_best_det = gbest

        # 记录本帧选中点是否静止：下一帧 _gate 会据此放宽 motion_prior 的半径。
        self._last_selected_static = bool(
            visi and self._last_best_det is not None
            and self._is_static(self._last_best_det))

        # Kalman 更新（未命中时上面已经 predict，这里只处理命中）
        if self._kf is not None and visi:
            if self._kf.x is None:
                self._kf.init((x, y))
            else:
                self._kf.update((x, y))

        # 统计"没被选中的候选"：反复出现在球远处的位置（墙灯/围网）累计到阈值后拉黑。
        # 开启静止抑制时只累计**静止**候选 —— 否则一旦跟错到静止球上，真球反而
        # 会被当成背景拉黑（旧逻辑的方向性问题）。
        if self.motion_prior and visi:
            for d in raw_dets:
                if self.static_suppress and not self._is_static(d):
                    continue
                dx, dy = d["xy"]
                if np.hypot(dx - x, dy - y) <= self.bg_min_dist:
                    continue
                key = (int(dx // self.bg_bin), int(dy // self.bg_bin))
                cnt = self._bg_counts.get(key, 0) + 1
                self._bg_counts[key] = cnt
                if cnt == self.bg_min_count:
                    self._blacklist.append(
                        np.array([(key[0] + 0.5) * self.bg_bin,
                                  (key[1] + 0.5) * self.bg_bin], dtype=np.float64))

        self._track.add(fi, x, y, visi, score)
        self._fid += 1
        if visi:
            self._miss = 0
            self._recent.append((fi, np.array([x, y], dtype=np.float64)))
            if len(self._recent) > 3:
                self._recent.pop(0)
            return (float(x), float(y)), True
        self._miss += 1
        return None, False

    def refresh(self):
        self._fid = 0
        self._track = Track()
        self._miss = 0
        self._recent.clear()
        self._bg_counts.clear()
        self._blacklist.clear()
        self._cand_hist.clear()
        self._static_ids.clear()
        self._last_selected_static = False
        self._last_best_det = None
        if self.use_kalman:
            self._kf = Kalman2D(self._kf_q, self._kf_r)
            self._kf_m2 = {}


__all__ = ["OnlineTracker", "Track"]
