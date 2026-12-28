"""训练轨迹修正模块（参考 TrackNetV3 InpaintNet）。

两阶段流程的第二阶段：WASB 检测器保持冻结，用
`ball_detect.tools.dump_wasb_predictions` 生成的预测 CSV 训练 1D U-Net。
推理时通过 `infer_heatmap --rectify` 作为可选后处理开关启用。

用法::

    python -m ball_detect.engine.train_rectifier \
        --config configs/tennis/wasb_rectifier_seq16_base.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from ball_detect.datasets.rectifier import RectifierWindowDataset
from ball_detect.models.rectifier import (
    LinearResidualRectifier, build_rectifier)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _abs(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _PROJECT_ROOT / p


def _log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _masked_mse(pred, gt, valid, sample_weight=None):
    w = valid.unsqueeze(-1).expand_as(pred)
    if sample_weight is not None:
        w = w * sample_weight[:, None, None]
    return ((pred - gt) ** 2 * w).sum() / (w.sum().clamp_min(1.0))


def _masked_mae(pred, gt, valid, finite_only=False):
    w = valid.unsqueeze(-1).expand_as(pred)
    if finite_only:
        ok = torch.isfinite(pred).float()
        pred = torch.nan_to_num(pred, nan=0.0)
        w = w * ok
    return ((pred - gt).abs() * w).sum() / (w.sum().clamp_min(1.0))


def _weighted_mse(pred, gt, valid, event_idx=None,
                  event_weight: float = 0.0, event_sigma: float = 2.0):
    """MSE，可选对落点附近做高斯加权。event_idx 是窗口内的落点帧（-1=无）。"""
    w = valid.unsqueeze(-1).expand_as(pred)
    if event_idx is not None and event_weight > 0:
        L = pred.shape[1]
        t = torch.arange(L, device=pred.device).unsqueeze(0)
        b = event_idx.to(pred.device).unsqueeze(1)
        has = (b >= 0)
        d = (t - b.clamp(min=0)).abs().float()
        ew = 1.0 + event_weight * torch.exp(-0.5 * (d / max(event_sigma, 1e-3)) ** 2)
        ew = torch.where(has, ew, torch.ones_like(ew))
        w = w * ew.unsqueeze(-1)
    return ((pred - gt) ** 2 * w).sum() / w.sum().clamp_min(1.0)


def _curvature_loss(pred, gt, valid, gt_vis):
    """二阶差分（曲率）损失，只算空洞及其相邻帧。"""
    p2 = pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]
    g2 = gt[:, 2:] - 2 * gt[:, 1:-1] + gt[:, :-2]
    near = (valid[:, :-2] + valid[:, 1:-1] + valid[:, 2:]) > 0
    gv = (gt_vis[:, :-2] * gt_vis[:, 1:-1] * gt_vis[:, 2:]) > 0
    w = (near & gv).float()
    return ((p2 - g2) ** 2 * w.unsqueeze(-1)).sum() / (w.sum().clamp_min(1.0) * 2.0)


def _linear_feats(coords_pred, mask, pred_vis, seq_len, device):
    """构造线性残差 rectifier 的 7 通道输入，并返回线性 base。

    通道: 0-1 coords-base, 2 mask, 3-4 base-c, 5 time, 6 gap_len。
    """
    B, L, _ = coords_pred.shape
    # 与 evaluate 的 base_mae 用同一个线性基线，保证初始模型 == 线性插值。
    base_raw = _linear_interp_baseline(coords_pred, mask, pred_vis)
    finite = torch.isfinite(base_raw).all(dim=-1).float()
    base = torch.nan_to_num(base_raw, nan=0.0)
    avail = (mask[:, :, 0] < 0.5) & (pred_vis > 0.5)
    c = torch.zeros(B, 2, device=base.device)
    for b in range(B):
        if avail[b].any():
            c[b] = coords_pred[b][avail[b]].mean(0)
    dev = (coords_pred - base) * (1.0 - mask)
    base_c = base - c[:, None, :]
    t = (torch.arange(L, device=base.device).float() / max(1, L) - 0.5)
    t = t.view(1, L, 1).expand(B, L, 1)
    gl = (mask.sum(1, keepdim=True) / max(1, L)).expand(B, L, 1)
    feats = torch.cat([dev, mask, base_c, t, gl], dim=-1)
    return feats, base, finite


def _linear_interp_baseline(coords, mask, pred_vis):
    """同 mask 下的线性插值基线（沿时间轴，用两侧最近的可见检测点连线）。

    coords: [B,L,2] 原始预测；mask: [B,L,1] 1=洞；pred_vis: [B,L] 该帧是否有检测
    没有任一侧端点时输出 NaN，由 _masked_mae(finite_only=True) 跳过。
    """
    B, L, _ = coords.shape
    device = coords.device
    hole = mask[..., 0] > 0.5
    avail = (~hole) & (pred_vis > 0)
    idx = torch.arange(L, device=device).expand(B, L)
    prev_idx = torch.cummax(torch.where(avail, idx, torch.full_like(idx, -1)),
                            dim=1).values
    next_idx = torch.flip(torch.cummin(
        torch.flip(torch.where(avail, idx, torch.full_like(idx, L)), [1]),
        dim=1).values, [1])
    has_prev, has_next = prev_idx >= 0, next_idx < L
    pc = torch.gather(coords, 1, prev_idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, 2))
    nc = torch.gather(coords, 1, next_idx.clamp(max=L - 1).unsqueeze(-1).expand(-1, -1, 2))
    span = (next_idx - prev_idx).clamp(min=1).float()
    w = ((idx - prev_idx).float() / span).unsqueeze(-1)
    interp = pc + (nc - pc) * w
    out = torch.where((has_prev & has_next).unsqueeze(-1), interp,
                      torch.zeros_like(interp))
    out = torch.where((has_prev & ~has_next).unsqueeze(-1), pc, out)
    out = torch.where((has_next & ~has_prev).unsqueeze(-1), nc, out)
    out = torch.where((~(has_prev | has_next)).unsqueeze(-1),
                      torch.full_like(out, float("nan")), out)
    return out


@torch.no_grad()
def evaluate(model, loader, device, use_amp: bool,
             linear_residual: bool = False, seq_len: int = 16):
    model.eval()
    tot_mse = tot_mae = tot_base = 0.0
    n_batches = 0
    for batch in loader:
        coords_in = batch["coords_in"].to(device)
        coords_pred = batch["coords_pred"].to(device)
        mask = batch["mask"].to(device)
        gt = batch["coords_gt"].to(device)
        valid = batch["valid"].to(device)
        pred_vis = batch["pred_vis"].to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16,
                            enabled=use_amp and device.startswith("cuda")):
            if linear_residual:
                feats, base_in, finite = _linear_feats(
                    coords_pred.float(), mask.float(), pred_vis.float(),
                    seq_len, device)
                out = model(feats, base_in)
            else:
                out = model(coords_in.float(), mask.float())
        out = out.float()
        # 基线：同一 mask 下的线性插值（不是原始预测，洞帧的预测是 0）
        base = _linear_interp_baseline(coords_pred.float(), mask.float(), pred_vis.float())
        if linear_residual:
            # 线性 base 无端点（NaN）的帧不参与比较，和 base_mae 口径一致。
            valid_eval = valid * finite
        else:
            valid_eval = valid
        tot_mse += float(_masked_mse(out, gt, valid_eval))
        tot_mae += float(_masked_mae(out, gt, valid_eval))
        tot_base += float(_masked_mae(base, gt, valid_eval, finite_only=True))
        n_batches += 1
    n = max(1, n_batches)
    return {"mse": tot_mse / n, "mae": tot_mae / n, "base_mae": tot_base / n}


def main():
    ap = argparse.ArgumentParser(description="训练 rectifier（TrackNetV3 式二阶段）")
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    d_cfg, m_cfg, t_cfg, o_cfg = cfg["data"], cfg["model"], cfg["train"], cfg["output"]
    if args.device:
        t_cfg["device"] = args.device
    if args.epochs:
        t_cfg["epochs"] = args.epochs
    if args.batch:
        t_cfg["batch"] = args.batch
    if args.lr:
        t_cfg["lr"] = args.lr

    device = t_cfg.get("device", "auto")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    torch.manual_seed(int(t_cfg.get("seed", 0)))

    seq_len = int(d_cfg.get("seq_len", 16))
    train_manifest = _abs(d_cfg["manifest"])
    val_manifest = _abs(d_cfg["val_manifest"]) if d_cfg.get("val_manifest") else None
    # 独立验证集：train 用全部 clip，val 也用全部 clip（不再内部切分）
    train_val_ratio = float(d_cfg.get("val_ratio", 0.1)) if val_manifest is None else 0.0
    val_split_ratio = float(d_cfg.get("val_ratio", 0.1)) if val_manifest is None else 1.0
    exclude_sources = d_cfg.get("exclude_sources", ["racketvision"])
    events_file = _abs(d_cfg["events_file"]) if d_cfg.get("events_file") else None
    event_kw = dict(
        exclude_sources=exclude_sources,
        events_file=events_file,
        auto_events=bool(d_cfg.get("auto_events", False)),
        event_min_prominence=float(d_cfg.get("event_min_prominence", 0.03)),
        event_center_prob=float(d_cfg.get("event_center_prob", 0.0)),
        bounce_mask_prob=float(d_cfg.get("bounce_mask_prob", 0.7)),
        bounce_mask_span=tuple(d_cfg.get("bounce_mask_span", (1, 5))),
        event_context=int(d_cfg.get("event_context", 4)),
        event_types=tuple(d_cfg.get("event_types", ("bounce",))),
        event_jitter=int(d_cfg.get("event_jitter", 4)),
        gt_input_prob=float(d_cfg.get("gt_input_prob", 0.0)),
        gt_input_noise=float(d_cfg.get("gt_input_noise", 0.0)),
        extra_mask_prob=float(d_cfg.get("extra_mask_prob", 0.0)))
    train_ds = RectifierWindowDataset(
        train_manifest, split="train", seq_len=seq_len,
        stride=int(d_cfg.get("train_stride", 1)),
        mask_ratio=float(d_cfg.get("mask_ratio", 0.3)),
        val_ratio=train_val_ratio,
        seed=int(t_cfg.get("seed", 0)),
        use_real_mask=bool(d_cfg.get("use_real_mask", True)),
        augment_random_mask=bool(d_cfg.get("augment_random_mask", True)),
        mask_mode=str(d_cfg.get("mask_mode", "scatter")),
        contiguous_prob=float(d_cfg.get("contiguous_prob", 0.5)),
        mask_max_gap=int(d_cfg.get("mask_max_gap", 10)),
        mask_edge_prob=float(d_cfg.get("mask_edge_prob", 0.2)),
        mask_max_cover=int(d_cfg.get("mask_max_cover", 12)),
        **event_kw)
    val_ds = RectifierWindowDataset(
        val_manifest or train_manifest, split="val", seq_len=seq_len,
        stride=int(d_cfg.get("val_stride", seq_len)),
        mask_ratio=0.0,
        val_ratio=val_split_ratio,
        seed=int(t_cfg.get("seed", 0)),
        use_real_mask=True, augment_random_mask=False,
        exclude_sources=exclude_sources)
    n_event = sum(1 for _, _, ev in train_ds.samples if ev >= 0)
    n_ord = len(train_ds.samples) - n_event
    w_event = 1.0 / max(1, n_event)
    w_ord = 1.0 / max(1, n_ord)
    _log(f"train windows={len(train_ds)} val windows={len(val_ds)} seq_len={seq_len} "
         f"mask_mode={train_ds.mask_mode} events={train_ds.n_events} "
         f"event_windows={train_ds.n_event_samples} "
         f"class event={n_event} ordinary={n_ord} "
         f"loss_w={w_event:.4g}/{w_ord:.4g} "
         f"gt_input_prob={train_ds.gt_input_prob} "
         f"excluded_clips={train_ds.n_excluded} duplicate_csv={train_ds.n_duplicate}")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit("[Error] rectifier 数据集为空，检查 manifest / val_ratio")

    probe = None
    probe_cls = None
    p_cfg = cfg.get("probe") or {}
    if p_cfg.get("enabled"):
        from ball_detect.evaluation.bounce_probe import BounceProbe
        probe_cls = BounceProbe
        probe = BounceProbe(
            merged=_abs(str(p_cfg["merged"])),
            gt_root=_abs(str(p_cfg["gt_root"])),
            stem=str(p_cfg["stem"]),
            bounces=p_cfg.get("bounces", [41]),
            radii=p_cfg.get("radii", [5, 4, 3, 2]),
            seq_len=seq_len, device=device,
            video=_abs(str(p_cfg["video"])) if p_cfg.get("video") else None)
        _log(f"probe: {probe.stem} bounces={probe.bounces} radii={probe.radii} "
             f"gt_frames={probe.gt_coverage}")

    workers = int(t_cfg.get("workers", 4))
    batch = int(t_cfg.get("batch", 64))
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,
                              num_workers=workers, drop_last=True,
                              pin_memory=device.startswith("cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False,
                            num_workers=workers, drop_last=False,
                            pin_memory=device.startswith("cuda"))

    backbone = str(m_cfg.get("backbone", "unet")).lower()
    linear_residual = bool(m_cfg.get("linear_residual", False))
    if linear_residual:
        init_from = m_cfg.get("init_from")
        model = LinearResidualRectifier(
            pretrained=str(_abs(init_from)) if init_from else None,
            in_dim=7,
            width=int(m_cfg.get("width", 32)),
            dilated=bool(m_cfg.get("dilated", False))).to(device)
        _log(f"model: LinearResidualRectifier init_from={init_from}")
    else:
        model = build_rectifier(
            backbone=backbone,
            in_dim=int(m_cfg.get("in_dim", 3)),
            width=int(m_cfg.get("width", 32)),
            dilated=bool(m_cfg.get("dilated", False)),
            channels=int(m_cfg.get("channels", 64)),
            dilations=tuple(m_cfg.get("dilations", (1, 2, 4, 8))),
            hidden=int(m_cfg.get("hidden", 64)),
            layers=int(m_cfg.get("layers", 2)),
            dropout=float(m_cfg.get("dropout", 0.1))).to(device)
    _log(f"model: backbone={backbone} params={sum(p.numel() for p in model.parameters())}")
    opt_name = str(t_cfg.get("optimizer", "adam")).lower()
    lr = float(t_cfg.get("lr", 1e-3))
    wd = float(t_cfg.get("weight_decay", 0.0))
    opt_params = list(model.parameters())
    optimizer = (torch.optim.AdamW(opt_params, lr=lr, weight_decay=wd)
                 if opt_name == "adamw" else torch.optim.Adam(opt_params, lr=lr))
    epochs = int(t_cfg.get("epochs", 100))
    sched_name = str(t_cfg.get("lr_scheduler", "step")).lower()
    if sched_name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(t_cfg.get("step_size", 30)),
            gamma=float(t_cfg.get("gamma", 0.1)))
    elif sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = None
    use_amp = bool(t_cfg.get("amp", True)) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(t_cfg.get("grad_clip", 1.0))

    out_dir = _abs(str(Path(o_cfg.get("project", "runs/tennis")) / o_cfg.get("name", "rectifier")))
    out_dir.mkdir(parents=True, exist_ok=True)
    _log(f"output -> {out_dir}")

    start_epoch = 0
    best_mae = float("inf")
    best_probe = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_mae = float(ckpt.get("best_mae", best_mae))
        best_probe = float(ckpt.get("best_probe", best_probe))
        _log(f"resume from {args.resume}: epoch {start_epoch}")
        if scheduler is not None and start_epoch > 0:
            # 续训：只把 scheduler 的 last_epoch 对齐到当前 epoch，保留 checkpoint
            # 里的 lr（已经按原计划衰减过）。逐次 step() 会把 gamma 再乘一次。
            scheduler.last_epoch = start_epoch
            _log(f"resume: scheduler last_epoch={start_epoch}, "
                 f"lr={optimizer.param_groups[0]['lr']:.2e}")

    es_patience = int(t_cfg.get("early_stop_patience", 0) or 0)
    es_min_delta = float(t_cfg.get("early_stop_min_delta", 1e-5))
    es_min_epochs = int(t_cfg.get("early_stop_min_epochs", 0))
    es_best = best_mae
    es_wait = 0

    log_interval = int(t_cfg.get("log_interval", 50))
    loss_cfg = t_cfg.get("loss", {}) or {}
    event_weight = float(loss_cfg.get("event_weight", 0.0))
    event_sigma = float(loss_cfg.get("event_sigma", 2.0))
    curvature_weight = float(loss_cfg.get("curvature_weight", 0.0))
    res_reg = float(loss_cfg.get("res_reg", 0.0))
    if linear_residual and res_reg:
        _log(f"linear residual regularization: res_reg={res_reg}")
    if event_weight or curvature_weight:
        _log(f"loss: event_weight={event_weight} sigma={event_sigma} "
             f"curvature_weight={curvature_weight}")
    # 先评估 zero-init/未训练模型（等于线性插值），并把它作为 best.pt 的起点；
    # 训练如果不能在真实验证空洞上超过线性，best.pt 就保留线性基线。
    if linear_residual and start_epoch == 0:
        init_val = evaluate(model, val_loader, device, use_amp,
                            linear_residual=True, seq_len=seq_len)
        best_mae = init_val["mae"]
        init_ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": -1,
            "config": {**dict(m_cfg), "seq_len": seq_len},
            "val": init_val,
            "train_loss": None,
            "probe": None,
            "best_mae": best_mae,
            "best_probe": best_probe,
        }
        torch.save(init_ckpt, out_dir / "best.pt")
        torch.save(init_ckpt, out_dir / "last.pt")
        _log(f"init/linear val mae {init_val['mae']:.6f} "
             f"mse {init_val['mse']:.6f} (base {init_val['base_mae']:.6f}) "
             f"-> saved best.pt")

    probe_hist = []
    for epoch in range(start_epoch, epochs):
        model.train()
        losses = []
        t0 = time.time()
        for bi, batch in enumerate(train_loader, 1):
            coords_in = batch["coords_in"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            gt = batch["coords_gt"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            optimizer.zero_grad()
            event_idx = batch.get("event_idx")
            gt_vis = batch.get("gt_vis")
            if linear_residual:
                coords_pred = batch["coords_pred"].to(device, non_blocking=True)
                pred_vis = batch["pred_vis"].to(device, non_blocking=True)
                feats, base_in, finite = _linear_feats(
                    coords_pred.float(), mask.float(), pred_vis.float(),
                    seq_len, device)
                with torch.autocast(device_type="cuda", dtype=torch.float16,
                                    enabled=use_amp):
                    out = model(feats, base_in)
                out = out.float()
                sw = None
                if event_idx is not None:
                    ev = event_idx.to(device) >= 0
                    sw = torch.where(
                        ev,
                        torch.tensor(w_event, device=device),
                        torch.tensor(w_ord, device=device))
                    sw = sw / sw.mean().clamp_min(1e-6)
                loss = _masked_mse(out, gt, valid * finite, sw)
                if res_reg > 0:
                    res = out - base_in
                    wres = valid * finite
                    loss = loss + res_reg * (
                        (res ** 2 * wres.unsqueeze(-1)).sum()
                        / (wres.sum().clamp_min(1.0) * 2.0))
            else:
                with torch.autocast(device_type="cuda", dtype=torch.float16,
                                    enabled=use_amp):
                    out = model(coords_in, mask)
                out = out.float()
                loss = _weighted_mse(
                    out, gt, valid,
                    event_idx.to(device) if event_idx is not None else None,
                    event_weight, event_sigma)
                if curvature_weight > 0 and gt_vis is not None:
                    loss = loss + curvature_weight * _curvature_loss(
                        out, gt, valid, gt_vis.to(device))
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            if log_interval and (bi % log_interval == 0 or bi == len(train_loader)):
                _log(f"epoch {epoch}/{epochs} | batch {bi}/{len(train_loader)} "
                     f"| loss {losses[-1]:.6f} avg {sum(losses)/len(losses):.6f}")
        if scheduler is not None:
            scheduler.step()

        val = evaluate(model, val_loader, device, use_amp,
                       linear_residual=linear_residual, seq_len=seq_len)
        train_loss = sum(losses) / max(1, len(losses))
        _log(f"epoch {epoch} | train {train_loss:.6f} | val mse {val['mse']:.6f} "
             f"| mae {val['mae']:.6f} (base {val['base_mae']:.6f}) "
             f"| {time.time()-t0:.1f}s")
        probe_res = None
        if probe is not None:
            probe_res = probe.run(model)
            _log(f"  [probe f{probe.bounces[0]} bounce/interp px] "
                 + probe_cls.format(probe_res))
            probe_hist.append({"epoch": epoch, "result": probe_res})
            (out_dir / "probe.json").write_text(
                json.dumps(probe_hist, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8")
            fig = out_dir / "probe_sweep.png"
            try:
                probe.render_sweep(model, fig)
                if epoch % 5 == 0:
                    shutil.copyfile(fig, out_dir / f"probe_sweep_e{epoch:03d}.png")
            except Exception as exc:   # 画图失败不影响训练
                _log(f"  [probe] render failed: {exc}")

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config": {**dict(m_cfg), "seq_len": seq_len},
            "val": val,
            "train_loss": train_loss,
            "probe": probe_res,
            "best_mae": best_mae,
            "best_probe": best_probe,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if val["mae"] < best_mae:
            best_mae = val["mae"]
            ckpt["best_mae"] = best_mae
            torch.save(ckpt, out_dir / "best.pt")
            _log(f"  saved best.pt (mae {best_mae:.6f})")
        if probe_res is not None:
            vals = [r["bounce_rect"] for by_n in probe_res.values()
                    for r in by_n.values()
                    if r and r["bounce_rect"] is not None]
            score = sum(vals) / len(vals) if vals else float("inf")
            if score < best_probe:
                best_probe = score
                ckpt["best_probe"] = best_probe
                torch.save(ckpt, out_dir / "best_probe.pt")
                _log(f"  saved best_probe.pt (probe {best_probe:.1f}px)")

        if val["mae"] < es_best - es_min_delta:
            es_best = val["mae"]
            es_wait = 0
        else:
            es_wait += 1
        if (es_patience > 0 and es_wait >= es_patience
                and (epoch + 1) >= es_min_epochs):
            _log(f"EARLY STOP: 连续 {es_wait} 轮没有提升 > {es_min_delta} "
                 f"(best {es_best:.6f})")
            break
    _log("done")


if __name__ == "__main__":
    main()
