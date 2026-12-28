#!/usr/bin/env python3
"""Score every training sample with the old v2 model (miss-based difficulty).

Classification is based on missed detection only (ignore false positives):
  - hard   : center frame visible but v2 misses it (no det or >4px off)
  - easy   : detected correctly with high peak confidence (threshold set later)
  - common : everything else (correct with lower confidence, negatives)

Writes tmp/train_difficulty_v2.json with per-sample stats.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ball_detect.datasets.wasb import WasbDataset, find_clips
from ball_detect.evaluation.heatmap_eval import load_model
from ball_detect.models.postprocessors.decode import decode_concomp
from ball_detect.utils.dl import worker_init_single_thread

TOL = 4.0
THR = 0.5


class Wrap(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, vis, (cx, cy) = self.base.get_eval_sample(i)
        return x, float(vis), float(cx), float(cy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/tennis/wasb_640_tversky_a05_b05_adaptive01_v2recipe.yaml')
    ap.add_argument('--ckpt', default='runs/tennis/wasb_640_official_adamw40_v2/best_f1.pt')
    ap.add_argument('--out', default='tmp/train_difficulty_v2.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    roots = cfg['data']['trainset']
    clips = find_clips(roots)
    norm = cfg['model'].get('normalize') or {'mean': [0.485, 0.456, 0.406],
                                              'std': [0.229, 0.224, 0.225]}
    ds = WasbDataset(clips, seq_len=3, height=360, width=640, target_type='binary',
                     target_radius=2.5, input_mode='rgb', normalize=norm,
                     horizontal_flip_p=0.0, skip_unusable=True)
    print('clips', len(clips), 'samples', len(ds), flush=True)

    model = load_model('wasb_ft', args.ckpt, args.device, weights='ema',
                       bn_eval=True, norm='imagenet')
    loader = DataLoader(Wrap(ds), batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0,
                        worker_init_fn=worker_init_single_thread)

    recs = []
    t0 = time.time()
    pos = ok = miss = 0
    neg = neg_fire = 0
    peaks_pos_tp = []
    errs_tp = []
    idx = 0
    with torch.no_grad():
        for b, (x, vis, cx, cy) in enumerate(loader):
            x = x.to(args.device, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                out = model(x)
                out = out[0] if isinstance(out, dict) else out
            hms = torch.sigmoid(out.float())[:, 1].cpu().numpy()  # center channel [B,H,W]
            vis_np = vis.numpy()
            cx_np = cx.numpy()
            cy_np = cy.numpy()
            for j in range(hms.shape[0]):
                hm = hms[j]
                peak = float(hm.max())
                dets = decode_concomp(hm, THR, score_mode='support') if peak > THR else []
                if dets:
                    pred = dets[0]['xy']
                    px, py = float(pred[0]), float(pred[1])
                else:
                    px = py = None
                v = int(vis_np[j] >= 1)
                gx, gy = float(cx_np[j]), float(cy_np[j])
                err = float(np.hypot(px - gx, py - gy)) if (v and px is not None) else None
                is_ok = bool(v and px is not None and err <= TOL)
                if v:
                    pos += 1
                    if is_ok:
                        ok += 1
                        peaks_pos_tp.append(peak)
                        errs_tp.append(err)
                    else:
                        miss += 1
                else:
                    neg += 1
                    if px is not None:
                        neg_fire += 1
                recs.append([idx, v, round(gx, 2) if v else 0.0, round(gy, 2) if v else 0.0,
                             None if px is None else round(px, 2),
                             None if py is None else round(py, 2),
                             round(peak, 4), None if err is None else round(err, 2), int(is_ok)])
                idx += 1
            if (b + 1) % 100 == 0:
                print(f'batch {b+1}/{len(loader)} elapsed {time.time()-t0:.0f}s '
                      f'pos={pos} ok={ok} miss={miss} neg={neg}', flush=True)

    # metadata per sample: clip dir + center frame
    meta = []
    for clip_idx, center in ds._samples:
        clip = ds._clips[clip_idx]
        fp = Path(clip['frames'][0])
        cd = fp.parent.parent
        try:
            clip_dir = str(cd.resolve().relative_to(Path.cwd().resolve()))
        except ValueError:
            clip_dir = str(cd)
        meta.append([clip_dir, int(center), str(fp.name)])

    payload = {
        'config': args.config,
        'ckpt': args.ckpt,
        'tol': TOL, 'threshold': THR,
        'num_samples': len(recs),
        'fields': ['idx', 'vis', 'gx', 'gy', 'px', 'py', 'peak', 'err', 'ok'],
        'meta_fields': ['clip_dir', 'center', 'first_frame'],
        'records': recs,
        'meta': meta,
    }
    Path(args.out).write_text(json.dumps(payload))
    print('SUMMARY: total', len(recs), 'pos', pos, 'ok', ok, 'miss(FN)', miss,
          f'({miss/max(1,pos)*100:.2f}%)', 'neg', neg, 'neg_fire(FP)', neg_fire,
          f'({neg_fire/max(1,neg)*100:.2f}%)')
    if peaks_pos_tp:
        q = np.quantile(peaks_pos_tp, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9])
        print('TP peak quantiles 1/5/10/25/50/75/90%:', [round(float(v), 3) for v in q])
        qe = np.quantile(errs_tp, [0.5, 0.75, 0.9, 0.95, 0.99])
        print('TP err quantiles 50/75/90/95/99%:', [round(float(v), 2) for v in qe])
    print('done ->', args.out)


if __name__ == '__main__':
    main()
