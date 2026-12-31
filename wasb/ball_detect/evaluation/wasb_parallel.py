"""Distributed evaluation for stateless WASB. Keep serial batch boundaries."""
from contextlib import contextmanager
import math

import torch
import torch.distributed as dist

from .heatmap_eval import evaluate, _compute_fly
from .heatmap_metrics import BallMetrics, CandidateMetrics


def batches_for_rank(size, batch, rank, world):
    """No padding, duplicate samples or change to the final partial batch."""
    if batch <= 0 or not 0 <= rank < world:
        raise ValueError((batch, rank, world))
    return [list(range(i, min(size, i + batch)))
            for i in range(rank * batch, size, world * batch)]


@torch.no_grad()
def sync_eval_model(module):
    # Include BN statistics and integer counters. Never rely on DDP buffer broadcasts.
    for tensor in module.state_dict().values():
        flat = tensor.contiguous()
        dist.broadcast(flat, src=0)
        if flat.data_ptr() != tensor.data_ptr():
            tensor.copy_(flat)


@contextmanager
def synchronized_copy(module):
    """Only ranks other than 0 need a temporary copy. Keep their training state intact."""
    import copy
    replica = copy.deepcopy(module) if dist.get_rank() else module
    sync_eval_model(replica)
    yield replica.eval()


def ordered_records(dataset, shards, batch_size):
    """Validate actual window IDs and each usable output before computing any metrics."""
    start = dataset.start
    by_index = [None] * len(dataset)
    for rank, (indices, records) in enumerate(shards):
        expected = [i for b in batches_for_rank(len(dataset), batch_size, rank, len(shards))
                    for i in b]
        if indices != expected:
            raise RuntimeError(f"Validation rank {rank}: missing, reordered or repeated windows")
        it = iter(records)
        for idx in indices:
            ci, center = dataset._samples[idx]
            clip = dataset._clips[ci]
            usable = clip.get("usable")
            row = []
            for j in range(getattr(dataset, "seq_len", 3)):
                frame = center + start + j
                if usable is not None and not usable[frame]:
                    continue
                rec = next(it, None)
                if rec is None or (rec["clip"], rec["frame"], rec["j"]) != (ci, frame, j):
                    raise RuntimeError(f"Invalid validation record at {idx=} {j=}")
                vis, x, y = clip["labels"][frame]
                if rec["gt_vis"] != (vis >= 1) or (vis >= 1 and
                        (rec["gt"] is None or math.dist(rec["gt"], (x, y)) > 1e-4)):
                    raise RuntimeError(f"Validation ground truth differs at {idx=} {j=}")
                if not math.isfinite(rec["conf"]) or (rec["pred"] is not None and
                        not all(map(math.isfinite, rec["pred"]))):
                    raise RuntimeError(f"Non-finite validation prediction at {idx=} {j=}")
                row.append(rec)
            by_index[idx] = row
        if next(it, None) is not None:
            raise RuntimeError(f"Validation rank {rank}: unexpected extra predictions")
    return [rec for row in by_index for rec in row]


def parallel_evaluate(model, dataset, device, *, records_out, batch_size, distributed=True, **kwargs):
    """Recompute all sequence metrics on rank zero, including cross-rank neighbors."""
    if (kwargs.get("mode") != "concomp" or kwargs.get("protocol") != "all"
            or not kwargs.get("skip_unusable") or not kwargs.get("traj_fly")
            or dataset.seq_len not in (3, 5, 7) or model.training):
        raise ValueError("Parallel evaluation requires WASB eval mode, 3/5/7 frames, all/concomp")
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    batches = batches_for_rank(len(dataset), batch_size, rank, world)
    records, indices = [], []
    if rank:
        kwargs["log_every"] = 0
    # Identical cuDNN algorithm selection even for ranks with different timing histories.
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True,
                                    allow_tf32=True):
        evaluate(model, dataset, device, batch_size=batch_size, records_out=records,
                 batch_indices=batches, seen_indices=indices, **kwargs)
    if distributed:
        shards = [None] * world if rank == 0 else None
        dist.gather_object((indices, records), shards, dst=0)
        if rank:
            return None
    else:
        shards = [(indices, records)]
    merged = ordered_records(dataset, shards, batch_size)
    multi = kwargs.get("match_candidates", True)
    metrics = (CandidateMetrics if multi else BallMetrics)(tolerance=4.0)
    for r in merged:
        if multi:
            pts = r["candidates"]
            if r["pred"] != (pts[0] if pts else None):
                raise RuntimeError("Top1 and candidate list disagree")
            metrics.add_candidates(pts, r["gt"], r["gt_vis"])
        else:
            metrics.add(r["pred"], r["pred"] is not None, r["gt"], r["gt_vis"])
    (metrics.fly_judged, metrics.fly_total, metrics.fly_vis,
     metrics.fly_neg, metrics.fly_unjudged) = _compute_fly(
        merged, kwargs.get("fly_thresh_vis", 10.), kwargs.get("fly_thresh_neg", 20.),
        kwargs.get("fly_max_gap", 10))
    records_out.extend(merged)
    return metrics
