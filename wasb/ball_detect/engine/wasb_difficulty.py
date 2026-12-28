"""Build the sampling table from the actual filtered training dataset, before optimization."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from ball_detect.evaluation.heatmap_eval import load_model, run_model
from ball_detect.models.postprocessors.decode import decode_concomp
from ball_detect.utils.dl import worker_init_single_thread


class CenterFrames(Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds.get_eval_sample(i)[0], i


def manifest(ds, cfg):
    model = cfg["model"]
    prf = cfg["data"]["prf"]
    if (model["frames_in"], model["frames_out"], model["init_from_key"], prf["decode"]) != (3, 3, "model_ema", "concomp"):
        raise ValueError("Difficulty refresh requires 3-frame WASB EMA and concomp")
    ckpt = Path(model["init_from"])
    root = Path.cwd().resolve()
    meta = []
    h = hashlib.sha256()
    for clip in ds._clips:
        folder = Path(clip["frames"][0]).parent.parent
        for name in ("build_meta.json", "Labels.csv", "Label.csv"):
            f = folder / name
            if f.is_file():
                h.update(f.read_bytes())
        h.update(json.dumps([Path(p).name for p in clip["frames"]]).encode())
    dirs = [str(Path(q["frames"][0]).parent.parent.resolve().relative_to(root)) for q in ds._clips]
    for ci, j in ds._samples:
        meta.append([dirs[ci], j, Path(ds._clips[ci]["frames"][0]).name])
    h.update(json.dumps(meta).encode())
    spec = dict(version=3, model=model, threshold=float(prf.get("threshold", .5)),
                decode="concomp/support", tol=4., ckpt_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                labels_sha256=h.hexdigest(), num_samples=len(ds))
    return spec, meta


def validate(table, spec, meta, ds):
    rows = table["records"]
    if table["spec"] != spec or table["meta"] != meta or len(rows) != len(ds):
        raise ValueError("difficulty metadata mismatch")
    for i, ((ci, j), r) in enumerate(zip(ds._samples, rows)):
        v, x, y = ds._clips[ci]["labels"][j]
        if len(r) != 9 or r[:4] != [i, int(v >= 1), x, y] or not 0 <= r[6] <= 1:
            raise ValueError(f"difficulty sample mismatch at {i}")
        if (r[4] is None) != (r[5] is None) or (r[4] is not None) != (r[6] > spec["threshold"]):
            raise ValueError(f"inconsistent detection at {i}")
        err = math.hypot(x - r[4], y - r[5]) if v and r[4] is not None else None
        if r[7] != err or r[8] != int(err is not None and err <= spec["tol"]):
            raise ValueError(f"incorrect difficulty at {i}")


@torch.no_grad()
def score(ds, cfg, spec, device, rank, world):
    model = load_model("wasb_ft", cfg["model"]["init_from"], device, weights="ema", norm="imagenet")
    if cfg["train"].get("channels_last"):
        model.to(memory_format=torch.channels_last)
    loader = DataLoader(CenterFrames(ds), sampler=range(rank, len(ds), world),
                        batch_size=cfg["train"].get("eval_batch", 8),
                        num_workers=cfg["train"]["workers"], pin_memory=str(device).startswith("cuda"),
                        worker_init_fn=worker_init_single_thread)
    rows = []
    for b, (images, idx) in enumerate(loader):
        maps = run_model(model, images, device)[:, 1]
        if not np.isfinite(maps).all():
            raise ValueError(f"Non-finite difficulty predictions at batch {b}")
        for i, hm in zip(idx.tolist(), maps):
            ci, j = ds._samples[i]
            vis, x, y = ds._clips[ci]["labels"][j]
            dets = decode_concomp(hm, spec["threshold"], score_mode="support")
            px, py = dets[0]["xy"] if dets else (None, None)
            err = math.hypot(x - px, y - py) if vis and dets else None
            rows.append([i, int(vis >= 1), x, y, px, py, float(hm.max()), err,
                         int(err is not None and err <= spec["tol"])])
        if rank == 0 and (b % 100 == 0 or b + 1 == len(loader)):
            print(f"difficulty rank0 batch {b+1}/{len(loader)}", flush=True)
    return rows


def ensure_table(ds, cfg, device, rank, world, resume=False):
    path = Path(cfg["data"]["difficulty_sampling"]["file"])
    # Rank 0 owns the decision so all workers enter the same collectives.
    if rank == 0:
        spec, meta = manifest(ds, cfg)
        refresh = True
        if path.exists():
            try:
                validate(json.loads(path.read_text()), spec, meta, ds)
                refresh = False
            except (KeyError, ValueError, TypeError, IndexError) as e:
                print(f"difficulty: {e}", flush=True)
    else:
        refresh, spec = None, None
    if world > 1:
        args = [refresh, spec]
        dist.broadcast_object_list(args, src=0)
        refresh, spec = args
    if not refresh:
        return
    if resume:
        raise RuntimeError("Missing or mismatched sampling table on resume")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if str(device).startswith("cuda") else []):
        local = score(ds, cfg, spec, device, rank, world)
    if world > 1:
        parts = [None] * world if rank == 0 else None
        dist.gather_object(local, parts, dst=0)
    else:
        parts = [local]
    if rank == 0:
        rows = sorted((r for part in parts for r in part), key=lambda r: r[0])
        table = dict(spec=spec, meta=meta, records=rows, num_samples=len(rows),
                     fields=["idx","vis","gx","gy","px","py","peak","err","ok"])
        validate(table, spec, meta, ds)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        tmp.write_text(json.dumps(table, allow_nan=False, separators=(",", ":")))
        validate(json.loads(tmp.read_text()), spec, meta, ds)
        tmp.replace(path)
        print(f"difficulty saved {len(rows)} rows -> {path}", flush=True)
    if world > 1:
        dist.barrier()
