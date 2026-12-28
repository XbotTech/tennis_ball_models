"""
Ball Detect — 通用球检测框架核心包。

提供可插拔的检测后端（box / heatmap）、推理/评估/过滤流程、可视化与通用工具。

用法：
    from ball_detect import PROJECT_ROOT
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

__all__ = ["PROJECT_ROOT"]
