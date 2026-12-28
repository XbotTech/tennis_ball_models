"""热图球检测模型效果对比（TrackNetV2 / TrackNetV4 / WASB）。

协议（与官方一致）：3 帧输入、512x288、中间帧热图 -> 球心、4px 容差、
precision/recall/F1/accuracy + MDE。

注意：模型 forward 输出的是原始 logits，这里统一 sigmoid 后再解码。

用法:
    python -m ball_detect.evaluation.compare_heatmap \
        --data data/tennis/val/tracknetv1 --games 8 9 10 \
        --tracknet2 tmp/weights/tracknetv2_tennis_best.pth.tar \
        --tracknet4 tmp/weights/tracknet_v4_epoch30.pt \
        --wasb tmp/weights/wasb_tennis_best.pth.tar
"""

import argparse
import time

import torch
from torch.utils.data import DataLoader, Dataset

from ball_detect.datasets.tracknet import TrackNetDataset
from ball_detect.evaluation.heatmap_metrics import BallMetrics
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.postprocessors.soft_argmax import _soft_argmax
from ball_detect.models.tracknet_v2 import TrackNetV2
from ball_detect.models.tracknet_v4 import TrackNetV2Official, TrackNetV4
from ball_detect.utils.dl import worker_init_single_thread


def decode_center(heatmap, threshold: float = 0.5):
    """单张热图 -> 球心 (x, y)，峰值低于阈值返回 None（无球）。"""
    x, y, conf = _soft_argmax(heatmap)
    if conf < threshold:
        return None
    return (x, y)


def run_model(model, x, device):
    """前向得到 logits -> sigmoid -> numpy [B, T, H, W]。

    与 ``heatmap_eval.run_model`` 口径一致：CUDA 上默认 fp16 混合精度
    （部署就是 fp16，见 2026-10-17 的约定）。
    """
    x = x.to(device)
    use_amp = torch.cuda.is_available() and str(device).startswith("cuda")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                         enabled=use_amp):
        if hasattr(model, "forward_logits"):
            out = model.forward_logits(x)  # TrackNetV4 原始 logits
        else:
            out = model(x)  # WASB/TrackNetV2 原始 logits
    if isinstance(out, dict):
        out = out[0]
    return torch.sigmoid(out).detach().float().cpu().numpy()


class _EvalDataset(Dataset):
    """把 get_eval_sample 包装成 DataLoader 可并行加载的形式。"""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, vis, (cx, cy) = self.base.get_eval_sample(i)
        return x, vis, cx, cy


def evaluate(model, dataset, device, threshold: float,
             batch_size: int = 8, workers: int = 4) -> BallMetrics:
    m = BallMetrics(tolerance=4.0)
    loader = DataLoader(_EvalDataset(dataset), batch_size=batch_size, shuffle=False,
                        num_workers=workers, drop_last=False,
                        worker_init_fn=worker_init_single_thread)
    model.eval()
    for x, vis, cx, cy in loader:
        heatmaps = run_model(model, x.to(device), device)  # [B, 3, H, W]
        for j in range(x.shape[0]):
            center_hm = heatmaps[j, 1]  # 中间帧热图
            pred = decode_center(center_hm, threshold)
            gt_visible = vis[j].item() >= 1
            gt_center = (cx[j].item(), cy[j].item()) if gt_visible else None
            m.add(pred, pred is not None, gt_center, gt_visible)
    return m


def load_ckpt(ckpt):
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    return d.get("model_state_dict", d)  # 兼容 {"model_state_dict": ...} 与裸 state_dict


def main():
    ap = argparse.ArgumentParser(description="热图球检测模型对比")
    ap.add_argument("--data", required=True, help="TrackNet 数据集根目录（如 data/tennis/val/tracknetv1）")
    ap.add_argument("--games", type=int, nargs="+", default=[8, 9, 10], help="测试 game 编号")
    ap.add_argument("--tracknet2", help="TrackNetV2（网球）权重路径")
    ap.add_argument("--tracknet4", help="TrackNetV4（官方网球）权重路径")
    ap.add_argument("--tracknet4_type", default="TypeB", choices=["TypeA", "TypeB"],
                    help="TrackNetV4 fusion 类型（默认 TypeB）")
    ap.add_argument("--wasb", help="WASB（网球）权重路径")
    ap.add_argument("--threshold", type=float, default=0.5, help="热图置信度阈值")
    ap.add_argument("--workers", type=int, default=4, help="数据加载进程数")
    ap.add_argument("--device", default=None, help="cuda 或 cpu（默认自动）")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  threshold={args.threshold}")

    dataset = TrackNetDataset(args.data, games=tuple(args.games), seq_len=3,
                              height=288, width=512)
    print(f"测试样本数: {len(dataset)}")

    models = {}
    if args.tracknet2:
        m = TrackNetV2Official(3)
        m.load_state_dict(load_ckpt(args.tracknet2))
        models["TrackNetV2(官方网球)"] = m.to(device).eval()
    if args.tracknet4:
        m = TrackNetV4(3, fusion_type=args.tracknet4_type)
        m.load_state_dict(load_ckpt(args.tracknet4))
        models[f"TrackNetV4(网球 {args.tracknet4_type})"] = m.to(device).eval()
    if args.wasb:
        m = HRNet(3, 3)
        m.load_state_dict(load_ckpt(args.wasb))
        models["WASB(网球)"] = m.to(device).eval()

    results = {}
    for name, model in models.items():
        t0 = time.time()
        m = evaluate(model, dataset, device, args.threshold, workers=args.workers)
        results[name] = m
        print(f"{name}: {m.summary()}  ({time.time()-t0:.1f}s)")

    print(f"\n{'model':16s} {'acc':>8s} {'prec':>8s} {'rec':>8s} {'f1':>8s} {'mde':>8s}")
    print("-" * 62)
    for name, m in results.items():
        print(f"{name:16s} {m.accuracy:8.4f} {m.precision:8.4f} {m.recall:8.4f} "
              f"{m.f1:8.4f} {m.mde:8.2f}")


if __name__ == "__main__":
    main()
