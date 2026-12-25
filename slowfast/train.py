"""Full-model fine-tuning with the original six-class and two-side objective."""

import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as fn
from common import (
    DATA,
    Clips,
    cfg,
    checkpoint,
    get,
    image,
    make_aux,
    metrics,
    save,
    seed,
    sha,
    targets,
)
from torch import nn
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
from torch.nn.parallel import DistributedDataParallel


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--epochs", type=int, default=6)
    args.add_argument("--batch", type=int, default=32, help="Clips per process")
    args.add_argument(
        "--smoke",
        action="store_true",
        help="Run two optimization steps and abbreviated validation",
    )
    args.add_argument("--tsm-weight", type=float, nargs="+")
    args.add_argument("--side-loss-weight", type=float)
    optargs = args.parse_args()
    settings = dict(
        side_loss_weight=2.0,
        tsm_weights=[4],
        epochs=optargs.epochs,
        seed=20261224,
        class_power=0.2,
    )
    H = optargs.out.resolve()
    if optargs.batch < 1 or optargs.epochs < 1:
        args.error("Batch size and epoch count must be positive")
    if "LOCAL_RANK" not in os.environ:
        args.error("Run using torchrun --standalone --nproc-per-node=1 or more")
    side = (
        optargs.side_loss_weight
        if optargs.side_loss_weight is not None
        else settings["side_loss_weight"]
    )
    sweep = optargs.tsm_weight or settings["tsm_weights"]
    assert side >= 0 and np.isfinite(side) and len(sweep) == len(set(sweep))
    r = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(r)
    dist.init_process_group("nccl", device_id=torch.device("cuda", r))
    if not r:
        H.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    seed(settings["seed"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rows = get(DATA / "train.json")
    val = get(DATA / "val.json")
    epochs = settings["epochs"]
    bs = optargs.batch
    batch = bs * world
    if optargs.smoke:
        epochs = 1
        # Retain all rows for class weighting, only run two batches.
        val = val[:batch]
    count = len(rows)
    if count // math.ceil(count / batch) < world:
        raise ValueError("Increase batch size for this world size")
    lr = 6e-5
    blr = 7e-6
    start = time.time()

    def log(*x):
        if not r:
            print(round(time.time() - start, 1), *x, flush=True)

    ys = np.array([x["y"] for x in rows])
    a = np.bincount(ys)
    weights = (a.mean() / a) ** settings["class_power"]
    cfg.update(
        epochs=epochs,
        lr=lr,
        backbone_lr=blr,
        batch=batch,
        seed=settings["seed"],
        manifest_sha256={
            k: sha(DATA / (k + ".json")) for k in ("train", "val", "split")
        },
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        smoke=optargs.smoke,
        class_weights=weights.tolist(),
        criterion="CE(action6) + side_loss_weight * CE(side2)",
        side_loss_weight=side,
        label_smoothing=0.03,
        mixup_probability=0.25,
        mixup_alpha=0.2,
        selection="val top-1 then macro F1",
        frozen_bn_stats=True,
    )
    expected = dict(
        train="202df888851ea4b26b3f670be97e256edc87d0664b1fc5a3848e74989ba1e559",
        val="0a8c04b1d84e18220b77bbc2bd39937bea9501ce5e0b671d204e225de9711056",
        split="812fe2658d30edf5b3f34b23c5ad8e86e368642f69d2c097744ac10a54450fcd",
    )
    if cfg["manifest_sha256"] != expected:
        raise ValueError("Expected the original reviewed window manifests")
    if get(DATA / "labels.json") != cfg["classes"]:
        raise ValueError("Class mapping changed")
    m = make_aux().cuda()
    initial = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    ddp = DistributedDataParallel(
        m, device_ids=[r], broadcast_buffers=False, gradient_as_bucket_view=True
    )
    ddp.register_comm_hook(None, bf16_compress_hook)
    head = list(m.network.head.parameters())
    body = [p for k, p in m.named_parameters() if not k.startswith("network.head.")]

    class Sampler:
        def __iter__(self):
            yield from shard

    loader = torch.utils.data.DataLoader(
        Clips(rows),
        batch_sampler=Sampler(),
        pin_memory=True,
        num_workers=3,
        prefetch_factor=2,
        persistent_workers=True,
    )
    vl = torch.utils.data.DataLoader(
        Clips(val),
        batch_size=bs,
        sampler=list(range(r, len(val), world)),
        pin_memory=True,
        num_workers=2,
        persistent_workers=True,
    )

    @torch.no_grad()
    def evaluate():
        m.eval()
        out = torch.zeros(len(val), 8, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for x, idx in vl:
                out[idx.cuda()] = m(image(x.cuda(non_blocking=True))).float()
        dist.all_reduce(out)
        y = np.array([v["y"] for v in val])
        z = out.cpu().numpy()
        return metrics(y, z[:, :6].argmax(1)) | dict(
            aux_acc=float((z[:, 6:].argmax(1) == y // 3).mean())
        )

    def aug(x):
        b = len(x)
        x = image(x)
        theta = torch.eye(2, 3, device="cuda")[None].repeat(b, 1, 1)
        sc = torch.rand(b, device="cuda") * 0.12 + 0.94
        theta[:, 0, 0] = theta[:, 1, 1] = sc
        theta[:, :, 2] = torch.rand((b, 2), device="cuda") * 0.12 - 0.06
        z = x.reshape(b, 24, 224, 224)
        grid = fn.affine_grid(theta, z.shape, align_corners=False)
        z = fn.grid_sample(z, grid, align_corners=False)
        return (
            z.view_as(x) * (0.86 + 0.28 * torch.rand(b, 1, 1, 1, 1, device="cuda"))
            + (torch.rand(b, 1, 1, 1, 1, device="cuda") - 0.5) * 0.45
        ).contiguous()

    for sw in sweep:
        name = f"side{side:g}_tsm{sw:g}"
        assert not (H / (name + ".pt")).exists(), name
        lab, norm = targets(rows, weights, sw)
        lab = lab.cuda()
        cfg.update(name=name, tsm_weight=sw, source_normalization=norm)
        if not r:
            save(H / (name + "_config.json"), cfg)
        m.load_state_dict(initial)
        opt = torch.optim.AdamW(
            [dict(params=head, lr=lr), dict(params=body, lr=blr)],
            weight_decay=0.05,
            fused=True,
        )
        seed(cfg["seed"] + r)
        log("start", name, norm)
        hist = []
        best = None
        log("ready", count, batch)
        for epoch in range(1, epochs + 1):
            ddp.train()
            for mm in m.modules():
                if isinstance(mm, nn.modules.batchnorm._BatchNorm):
                    mm.eval()
            order = np.random.default_rng(cfg["seed"] + epoch).permutation(count)
            steps = math.ceil(count / batch)
            blocks = np.array_split(order, steps)
            if optargs.smoke:
                blocks = blocks[:2]
            shard = [a[r::world].tolist() for a in blocks]
            tot = torch.zeros(2, device="cuda")
            for j, (x, idx) in enumerate(loader):
                step = (epoch - 1) * steps + j
                fac = min(1, (step + 1) / 20) * (
                    0.15 + 0.85 * (1 + math.cos(math.pi * step / (epochs * steps))) / 2
                )
                for group, l in zip(opt.param_groups, [lr, blr]):
                    group["lr"] = l * fac
                ii = idx.cuda(non_blocking=True)
                target = lab[ii]
                xx = aug(x.cuda(non_blocking=True))
                if random.random() < 0.25:
                    perm = torch.randperm(len(xx), device="cuda")
                    w = np.random.beta(0.2, 0.2)
                    xx = xx.lerp(xx[perm], w)
                    target = target.lerp(target[perm], w)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = ddp(xx)
                    act = fn.cross_entropy(pred[:, :6], target, reduction="sum")
                    aux = fn.cross_entropy(
                        pred[:, 6:], target.reshape(-1, 2, 3).sum(2), reduction="sum"
                    )
                    ce = act + side * aux
                    loss = world * ce / len(blocks[j])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                tot += torch.stack([act.detach(), aux.detach()])
                if j % 25 == 0:
                    log(
                        "epoch",
                        epoch,
                        j + 1,
                        steps,
                        "loss",
                        round(loss.item(), 4),
                        "MiB",
                        round(torch.cuda.max_memory_reserved() / 2**20),
                    )
            dist.all_reduce(tot)
            seen = sum(map(len, blocks))
            score = evaluate()
            if r == 0:
                rec = dict(
                    epoch=epoch,
                    metrics=score,
                    loss=(tot[0] + side * tot[1]).item() / seen,
                    action_loss=tot[0].item() / seen,
                    side_loss=tot[1].item() / seen,
                )
                hist.append(rec)
                save(H / (name + "_history.json"), hist)
                log(
                    "validation",
                    name,
                    epoch,
                    score["accuracy"],
                    score["macro_f1"],
                    rec["loss"],
                )
                rank = (score["accuracy"], score["macro_f1"])
                if best is None or rank > best:
                    best = rank
                    checkpoint(
                        H / (name + ".pt"),
                        dict(model=m.state_dict(), config=cfg, epoch=epoch),
                    )
                    save(H / (name + ".json"), rec)
            dist.barrier()
    log("DONE")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
