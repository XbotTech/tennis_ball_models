"""Train only a per-frame net-fault head on frozen Joint4 features."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from base import sha
from models.joint_tcn import NET_FAULT_THRESHOLD, net_fault_peaks
from models.net_geometry import for_samples
from netdata import line
from netfault_features import BASE_SHA, ROOT, selected


class NetFaultHead(nn.Module):
    """No feedback into the original scores, geometric or motion outputs."""

    def __init__(self, with_net=False):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv1d(512, 32, 1), nn.BatchNorm1d(32), nn.SiLU(), nn.Dropout1d(0.2)
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(32 + 12, 48, 5, padding=2),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Conv1d(48, 48, 5, dilation=2, padding=4),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Dropout1d(0.15),
            nn.Conv1d(48, 32, 5, dilation=3, padding=6),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 1, 1),
        )

        # Optional parallel convolution. Initialize as the original no-profile head.
        self.with_net = with_net
        if with_net:
            with torch.random.fork_rng(devices=[]):
                self.geometry = nn.Conv1d(5, 48, 5, padding=2, bias=False)
                nn.init.zeros_(self.geometry.weight)

    def forward(self, h, tracks, xyz, net_points=None):
        # All geometry is computed from existing inputs or frozen predictions.
        px, py, dx, dy = tracks[:, :, :4].unbind(-1)
        _, height, depth = xyz.unbind(-1)
        geom = line(tracks) - py

        def step(v):
            return torch.cat((v[:, :1] - v[:, :1], v[:, 1:] - v[:, :-1]), 1)

        cues = torch.stack(
            [
                px,
                py,
                dx * 50,
                dy * 50,
                abs(dx) * 50,
                abs(dy) * 50,
                tracks[:, :, 12],
                geom * 20,
                height,
                depth * 0.25,
                step(depth) * 2,
                step(height) * 4,
            ],
            1,
        )
        reduced = self.reduce(h)
        hidden = self.temporal[0](torch.cat((reduced, cues.clamp(-5, 5)), 1))
        if self.with_net:
            if net_points is None:
                raise ValueError("Missing net_points")
            lx, ly, rx, ry, known = net_points[:, :, None].unbind(1)
            valid = known * tracks[:, :, 12]
            extra = torch.stack(
                (
                    (lx - px) * 2,
                    (ly - py) * 20,
                    (rx - px) * 2,
                    (ry - py) * 20,
                    valid,
                ),
                1,
            )
            hidden = hidden + self.geometry(extra.clamp(-5, 5) * valid[:, None, :])
        return self.temporal[1:](hidden).squeeze(1)


def dataset(args, tag):
    a = selected(args.data, tag)
    feat = np.load(args.features / f"{tag}.npy", mmap_mode="r")
    index = {
        r["id"]: r for r in json.loads((args.data / f"{tag}_labels.json").read_text())
    }
    videos = np.array([index[k]["video_id"] for k in a["id"]])
    assert len(feat) == len(videos)
    assert not (a["contact"] & ~a["mask"]).any()
    # Joint4 channels are six scores, xyz and motion_hit.
    x = [
        torch.tensor(t, device=args.device)
        for t in (feat, a["tracks"], a["joint4"][:, :, 6:9])
    ]
    if args.with_net:
        x.append(torch.tensor(for_samples(args.data, tag, a), device=args.device))
    return x, a, videos


def fit(x, a, ids, epochs, device, seed):
    torch.manual_seed(seed)
    net = NetFaultHead(with_net=len(x) == 4).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.005)
    mask = torch.tensor(a["mask"], device=device, dtype=torch.float32)
    contact = torch.tensor(a["contact"], device=device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (torch.arange(-5, 6, device=device) / 1.6) ** 2)
    target = F.conv1d(contact[:, None], kernel[None, None], padding=5).squeeze(1)
    # The mask alone determines whether a time step contributes a loss.
    weight = torch.tensor(20.0, device=device)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    net.train()
    ids = torch.tensor(ids, device=device)
    for ep in range(epochs):
        total = 0.0
        for idx in ids[torch.randperm(len(ids), device=device)].split(48):
            out = net(*(u[idx] for u in x))
            loss = F.binary_cross_entropy_with_logits(
                out, target[idx], pos_weight=weight, reduction="none"
            )
            loss = (loss * mask[idx]).sum() / mask[idx].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(idx)
        scheduler.step()
        if ep == 0 or (ep + 1) % 5 == 0:
            print("epoch", ep + 1, "loss", round(total / len(ids), 6), flush=True)
    return net.eval()


@torch.inference_mode()
def predict(net, x, idx):
    return np.concatenate(
        [
            net(*(u[j] for u in x)).sigmoid().cpu().numpy()
            for j in np.array_split(idx, max(1, len(idx) // 64))
        ]
    )


def measure(prob, a, ids, threshold, tol=5):
    tp = fp = fn = neg = neg_fp = 0
    errors = []
    for p, i in zip(prob, ids, strict=True):
        peaks = net_fault_peaks(p, threshold)
        peaks = peaks[a["mask"][i, peaks]]
        truth = np.flatnonzero(a["contact"][i])
        found = False
        if len(truth):
            if len(peaks):
                err = int(np.abs(peaks - truth[0]).min())
                if err <= tol:
                    found = True
                    errors.append(err)
            fn += int(not found)
        else:
            neg += 1
            neg_fp += int(len(peaks) > 0)
        tp += int(found)
        fp += len(peaks) - int(found)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        negative_shots=neg,
        negative_shot_fp=neg_fp,
        matched_mae=float(np.mean(errors)) if errors else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1228)
    parser.add_argument(
        "--with-net",
        action="store_true",
        help="Use upper tape points 17 and 18",
    )
    args = parser.parse_args()
    hashes = json.loads((args.features / "hashes.json").read_text())
    if hashes != {
        "base": BASE_SHA,
        **{s: sha(args.data / f"{s}_windows.npz") for s in ("train", "val")},
    }:
        raise ValueError("Feature cache does not match inputs")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    x, a, videos = dataset(args, "train")
    # Keep calibration for diagnostics. Inference uses the fixed independent peak threshold.
    rng = np.random.default_rng(args.seed)
    groups = rng.permutation(np.unique(videos))
    hold = np.isin(videos, groups[::5])
    cal = np.flatnonzero(hold)
    total = np.arange(len(videos))
    print(
        "training, calibration",
        len(total) - len(cal),
        len(cal),
        "positive calibration",
        a["contact"][cal].sum(),
    )
    assert 0 < a["contact"][cal].sum() < len(cal)
    net = fit(x, a, total[~hold], args.epochs, args.device, args.seed)
    pred = predict(net, x, cal)
    choices = {
        float(t): measure(pred, a, cal, float(t)) for t in np.arange(10, 96, 2) / 100
    }
    calibrated = max(choices, key=lambda t: choices[t]["f1"])
    threshold = NET_FAULT_THRESHOLD
    print(
        "calibration",
        calibrated,
        choices[calibrated],
        "inference",
        threshold,
        flush=True,
    )
    net = fit(x, a, total, args.epochs, args.device, args.seed)
    torch.save(
        dict(
            head=net.state_dict(),
            threshold=threshold,
            base=BASE_SHA,
            with_net=args.with_net,
        ),
        args.out / "net_fault.pt",
    )
    del x
    xv, av, vv = dataset(args, "val")
    assert not set(vv) & set(videos)
    ids = np.arange(len(vv))
    prob = predict(net, xv, ids)
    np.savez_compressed(args.out / "val_predictions.npz", id=av["id"], prob=prob)
    metrics = {str(t): measure(prob, av, ids, threshold, t) for t in (2, 3, 5)}
    report = dict(
        base_sha=BASE_SHA,
        points_sha=sha(args.data / "net_points.json") if args.with_net else None,
        seed=args.seed,
        epochs=args.epochs,
        threshold=threshold,
        train_windows=len(total),
        val_windows=len(ids),
        train_pos=int(a["contact"].sum()),
        val_pos=int(av["contact"].sum()),
        calibration_videos=groups[::5].tolist(),
        calibration_threshold=calibrated,
        calibration=choices[calibrated],
        validation_by_frame_tolerance=metrics,
    )
    (args.out / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print("validation", metrics, flush=True)


if __name__ == "__main__":
    main()
