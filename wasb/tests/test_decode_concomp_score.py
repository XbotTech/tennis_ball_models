"""decode_concomp 的候选打分口径（零第三方依赖，pytest 与直接运行都支持）。

合成一张热图：一个正常球（peak 0.8、面积约 30）、一个弥散大块
（peak 0.6、面积 100+）、一个单像素尖峰（0.95）。三种口径应当分别把
不同的候选排到第一，用来锁定 ``support`` 的行为。

跑法（二选一）::

    PYTHONPATH=. .venv/Scripts/python.exe tests/test_decode_concomp_score.py
    PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/test_decode_concomp_score.py -v
"""
from __future__ import annotations

import math

import numpy as np

from ball_detect.models.postprocessors.decode import (CONCOMP_AREA_REF,
                                                      decode_concomp,
                                                      decode_dets)

H, W = 288, 512
BALL_XY = (120.0, 100.0)
BIG_XY = (380.0, 200.0)
SPIKE_XY = (480.0, 260.0)


def _blob(hm, cx, cy, peak, sigma):
    yy, xx = np.mgrid[0:H, 0:W]
    hm += peak * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)))


def _heatmap():
    hm = np.zeros((H, W), dtype=np.float32)
    _blob(hm, *BALL_XY, 0.80, 3.2)   # 真球：略宽于 sigma=2.5，面积 ~30
    _blob(hm, *BIG_XY, 0.60, 10.0)   # 弥散假阳性：面积 100+
    hm[int(SPIKE_XY[1]), int(SPIKE_XY[0])] = 0.95
    return np.clip(hm, 0.0, 1.0)


def _nearest(dets, xy):
    return min(dets, key=lambda d: math.hypot(d["xy"][0] - xy[0],
                                              d["xy"][1] - xy[1]))


def test_support_score_prefers_ball_over_big_blob():
    dets = decode_concomp(_heatmap(), 0.5)
    assert len(dets) == 3
    best = dets[0]
    assert math.hypot(best["xy"][0] - BALL_XY[0],
                      best["xy"][1] - BALL_XY[1]) < 1.5
    # det 同时保留原始证据字段
    assert {"mass", "peak", "area", "mean"} <= set(best)
    assert abs(best["peak"] - 0.80) < 0.02
    assert abs(best["area"] - 30) <= 4
    # score 不是概率，只保证降序
    assert dets[0]["score"] >= dets[1]["score"] >= dets[2]["score"]


def test_mass_mode_reproduces_old_problem():
    dets = decode_concomp(_heatmap(), 0.5, score_mode="mass")
    best = dets[0]
    assert math.hypot(best["xy"][0] - BIG_XY[0],
                      best["xy"][1] - BIG_XY[1]) < 1.5
    assert best["area"] > 3 * CONCOMP_AREA_REF


def test_peak_mode_prefers_spike():
    dets = decode_concomp(_heatmap(), 0.5, score_mode="peak")
    best = dets[0]
    assert math.hypot(best["xy"][0] - SPIKE_XY[0],
                      best["xy"][1] - SPIKE_XY[1]) < 1.0


def test_area_cap_limits_giant_blob():
    dets = decode_concomp(_heatmap(), 0.5)
    big = _nearest(dets, BIG_XY)
    ball = _nearest(dets, BALL_XY)
    # 大块面积远超 1.5*AREA_REF，但封顶后不能靠面积压过真球
    assert big["area"] > 1.5 * CONCOMP_AREA_REF
    assert ball["score"] > big["score"]


def test_decode_dets_passes_score_mode():
    hm = _heatmap()
    dets = decode_dets(hm, "concomp", 0.5, score_mode="mass")
    best = dets[0]
    assert math.hypot(best["xy"][0] - BIG_XY[0],
                      best["xy"][1] - BIG_XY[1]) < 1.5
    # 点解码没有 area/mass，但 score 与 peak 都在
    spike = decode_dets(hm, "argmax", 0.5)
    assert spike and {"score", "peak"} <= set(spike[0])


def test_unknown_score_mode_raises():
    try:
        decode_concomp(_heatmap(), 0.5, score_mode="nope")
    except ValueError:
        return
    raise AssertionError("未知 score_mode 应抛 ValueError")


def _main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {name}: {e}")
        except Exception as e:                                # noqa: BLE001
            failed += 1
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    import sys
    sys.exit(_main())
