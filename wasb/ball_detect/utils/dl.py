"""DataLoader 公共辅助。"""

from __future__ import annotations

import cv2

__all__ = ["worker_init_single_thread"]


def worker_init_single_thread(_worker_id: int) -> None:
    """DataLoader worker 初始化钩子：把 OpenCV 线程数压到 1。

    **为什么必须做**（2026-10-16 实测）：OpenCV 在本机默认 ``getNumThreads() = 24``
    （可以用 ``cv2.getNumThreads()`` 自查），而机器只有 12 个逻辑核。每个 DataLoader
    worker 进程都会各自再开这么多线程 —— workers=4 就是 96 个线程、workers=8 是 192 个 ——
    全部在抢同样 12 个核，context switch 把开销吃掉，**比单线程还慢**。

    实测（event test 2374 样本，batch=8，workers=4，288x512）：

        ==================  ============
        设置                取数速率
        ==================  ============
        默认（24 线程）      76.8 ms/样本
        setNumThreads(1)    55.9 ms/样本   ← 1.37x
        setNumThreads(0)    53.8 ms/样本   ← 1.43x
        ==================  ============

    取 0 而不是 1：这是 OpenCV 里"禁用多线程"的标准写法，**ultralytics 也是这么做的**
    （``ultralytics/utils/__init__.py`` 模块级就写 ``cv2.setNumThreads(0)``，注释
    "prevent OpenCV from multithreading (incompatible with PyTorch DataLoader)"）。
    本机实测 0 和 1 效果相同（``getNumThreads()`` 都变 1），所以对齐生态写法更省心。

    热图链路的图很小（288x512），resize / 颜色转换本来就不值得并行。

    注意：Windows 上 DataLoader 用 ``spawn``，这个函数**必须是模块级**的（可 pickle），
    不能是闭包或局部函数，否则 worker 会起不来（`exited unexpectedly`）。
    """
    cv2.setNumThreads(0)
