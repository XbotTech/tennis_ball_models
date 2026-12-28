"""letterbox 变换的回归测试（零第三方依赖，pytest 与直接运行都支持）。

最关键的一条是 ``test_16x9_is_bitwise_identical_to_resize``：
历史训练集与验证集 100% 是 16:9，letterbox 在那批数据上必须与旧的
``cv2.resize(img, (512, 288))`` **逐像素相同**，否则所有既有权重与历史 P/R 指标
（WASB P 0.9739 / R 0.9794 / MDE 1.22）就失去可比性。

跑法（二选一）::

    PYTHONPATH=. .venv/Scripts/python.exe tests/test_letterbox.py
    PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/test_letterbox.py -v
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ball_detect.letterbox import (PAD_VALUE, apply_letterbox,
                                   build_letterbox_transform)

TARGET_W, TARGET_H = 512, 288

# 训练集/验证集实际出现过的分辨率（全部 16:9）+ 新入库的非 16:9 素材
SIXTEEN_NINE = [(1280, 720), (1920, 1080)]
OFF_RATIO = [(2158, 1080), (1776, 1080), (1128, 720),
             (1080, 1440), (1080, 1920), (720, 1280)]


def _approx(a: float, b: float, rel: float = 1e-9, abs_: float = 1e-9) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def test_16x9_has_zero_padding_and_uniform_scale():
    for w, h in SIXTEEN_NINE:
        t = build_letterbox_transform(w, h, TARGET_W, TARGET_H)
        assert (t.pad_x, t.pad_y) == (0, 0), f"{w}x{h}: 16:9 不应产生填充"
        assert (t.resized_w, t.resized_h) == (TARGET_W, TARGET_H)
        # scale 必须同时等于按轴拉伸的两个因子
        assert _approx(t.scale, TARGET_W / w), f"{w}x{h}: scale 与水平因子不符"
        assert _approx(t.scale, TARGET_H / h), f"{w}x{h}: scale 与垂直因子不符"


def test_16x9_is_bitwise_identical_to_resize():
    """核心回归：16:9 下 letterbox 与旧 resize 逐像素一致。"""
    rng = np.random.default_rng(0)
    for w, h in SIXTEEN_NINE:
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        t = build_letterbox_transform(w, h, TARGET_W, TARGET_H)
        lb = apply_letterbox(img, t)
        ref = cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
        assert lb.shape == ref.shape, f"{w}x{h}: 形状不同"
        assert np.array_equal(lb, ref), \
            f"{w}x{h}: letterbox 与 cv2.resize 不一致（最大差 {np.abs(lb.astype(int) - ref.astype(int)).max()}）"


def test_geo_roundtrip():
    """原图坐标 -> 热图 -> 原图 必须回到原点。"""
    for w, h in SIXTEEN_NINE + OFF_RATIO:
        t = build_letterbox_transform(w, h, TARGET_W, TARGET_H)
        for x, y in [(0.0, 0.0), (w / 2, h / 2), (w - 1.0, h - 1.0), (w * 0.3, h * 0.7)]:
            mx, my = t.raw_to_model(x, y)
            rx, ry = t.model_to_raw(mx, my)
            assert _approx(rx, x, abs_=1e-6), f"{w}x{h} x 往返 {rx} != {x}"
            assert _approx(ry, y, abs_=1e-6), f"{w}x{h} y 往返 {ry} != {y}"


def test_off_ratio_keeps_aspect_and_pads():
    """非 16:9：等比缩放（不拉伸）+ 居中填充，内容严格落在填充区内。"""
    rng = np.random.default_rng(1)
    for w, h in OFF_RATIO:
        t = build_letterbox_transform(w, h, TARGET_W, TARGET_H)
        # 单一 scale -> 缩放后宽高比仍等于原图宽高比（这是与拉伸的根本区别）
        assert _approx(t.resized_w / t.resized_h, w / h, rel=2e-2), \
            f"{w}x{h}: 缩放后宽高比 {t.resized_w / t.resized_h:.4f} 偏离原图 {w / h:.4f}"
        assert t.resized_w <= TARGET_W and t.resized_h <= TARGET_H
        # 至少有一个轴填满（letterbox 的定义）
        assert t.resized_w == TARGET_W or t.resized_h == TARGET_H, \
            f"{w}x{h}: 没有轴填满目标尺寸，说明没有充分利用画布"

        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        out = apply_letterbox(img, t)
        assert out.shape == (TARGET_H, TARGET_W, 3)
        # 填充区必须是 PAD_VALUE 灰色
        if t.pad_x > 0:
            assert np.all(out[:, :t.pad_x] == PAD_VALUE), f"{w}x{h}: 左填充不是 {PAD_VALUE}"
            assert np.all(out[:, TARGET_W - t.pad_x:] == PAD_VALUE), f"{w}x{h}: 右填充不是 {PAD_VALUE}"
        if t.pad_y > 0:
            assert np.all(out[:t.pad_y, :] == PAD_VALUE), f"{w}x{h}: 上填充不是 {PAD_VALUE}"
            assert np.all(out[TARGET_H - t.pad_y:, :] == PAD_VALUE), f"{w}x{h}: 下填充不是 {PAD_VALUE}"


def test_flip_consistency_when_no_padding():
    """无填充时「先镜像再 letterbox」与「先 letterbox 再镜像」等价。

    有填充且左右填充不等（(target-resized) 为奇数）时二者差 ≤1px，属已知观感
    差异，故这里只断言无填充这一支。
    """
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    t = build_letterbox_transform(1280, 720, TARGET_W, TARGET_H)
    a = apply_letterbox(np.ascontiguousarray(img[:, ::-1]), t)
    b = apply_letterbox(img, t)[:, ::-1]
    assert np.array_equal(a, b)


def test_rejects_degenerate_size():
    for bad in [(0, 720), (1280, 0), (-1, 720)]:
        try:
            build_letterbox_transform(bad[0], bad[1], TARGET_W, TARGET_H)
        except ValueError:
            continue
        raise AssertionError(f"{bad} 应抛 ValueError")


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
