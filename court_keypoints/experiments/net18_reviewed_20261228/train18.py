import os, sys, time, math, json, cv2, random, copy, numpy as np, torch
from pathlib import Path
from net18_model import Posts, features, F
from ultralytics import YOLO
from predict18 import original
from concurrent.futures import ThreadPoolExecutor

torch.set_num_threads(3)
cv2.setNumThreads(1)
M = Path(os.environ["M"])
Y = Path(os.environ["Y"])
data = json.loads((Y / "snapshot.json").read_bytes())
assert len(data) == 732 and all(r["net_post_status"] == "reviewed" for r in data)
assert (
    len(
        {r["sha"] for r in data if r["split"] == "train"}
        & {r["sha"] for r in data if r["split"] == "val"}
    )
    == 0
)


def load(row):
    im = cv2.imread(row["file"])
    x, s, (l, t) = original.preprocess(im)
    xy = [
        [row["points"][k][0] * s + l, row["points"][k][1] * s + t]
        if k in row["points"]
        else [-1, -1]
        for k in ("17", "18")
    ]
    return (np.rint(x[0] * 255).astype("uint8"), xy, 1280 / row["wh"][0] / s)


def cache(split):
    rows = [r for r in data if r["split"] == split]
    with ThreadPoolExecutor(6) as pool:
        packs = list(pool.map(load, rows))
    return tuple(torch.as_tensor(np.stack(k), device="cuda") for k in zip(*packs))


def augment(im, pt):
    b = len(im)

    def rand(*sz):
        return torch.rand(b, *sz, device=im.device) * 2 - 1

    a = rand() * 0.085
    cs = a.cos()
    sn = a.sin()
    sx = 1 + rand() * 0.14
    sy = sx * (1 + rand() * 0.045)
    flip = rand() < 0
    sx = torch.where(flip, -sx, sx)
    mat = torch.stack([sx * cs, -sy * sn, sx * sn, sy * cs], 1).view(b, 2, 2)
    v = torch.tensor([384.0, 224.0], device=im.device)
    trans = rand(2) * v * 0.11
    inv = torch.stack([cs / sx, sn / sx, -sn / sy, cs / sy], 1).view(b, 2, 2)
    shift = -torch.bmm(inv, trans[:, :, None])
    theta = torch.cat((inv * v, shift), 2) / v[None, :, None]
    grid = F.affine_grid(theta, im.shape, align_corners=False)
    img = F.grid_sample(im - 0.447, grid, align_corners=False) + 0.447
    img = (
        img * (1 + 0.28 * rand(1, 1, 1) + 0.075 * rand(3, 1, 1)) + 0.055 * rand(1, 1, 1)
    ).clamp(0, 1)
    visible = pt[:, :, 0] >= 0
    xy = (pt - v) @ mat.transpose(1, 2) + v + trans[:, None]
    visible = visible & ((xy >= 0) & (xy < 2 * v)).all(2)
    return (
        img,
        torch.where(flip[:, None, None], xy.flip(1), xy),
        torch.where(flip[:, None], visible.flip(1), visible),
    )


@torch.no_grad()
def evaluate(h, base, valid):
    im, gt, scale = valid
    p = torch.cat([h.decode(h(*features(base, x.float() / 255))) for x in im.split(16)])
    d = ((p[:, :, 6:8] - gt).norm(dim=2) * scale[:, None]).cpu().numpy()
    good = (gt[:, :, 0] >= 0).cpu().numpy()
    scores = p[:, :, 4].cpu().numpy()
    have = scores > 0.25
    e = d[good & have]
    denom = good.sum() + have.sum()
    res = {f"f{t}": float(2 * (e <= t).sum() / denom) for t in (3, 6, 10)}
    res.update(
        pred=int(have.sum()),
        median=float(np.median(e)) if len(e) else 1e3,
        low=float(scores[good].min()),
    )
    return res


def train(save, seed, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    save = Path(save)
    save.mkdir()
    base = YOLO(str(M / "models/court_best.pt")).model.float().eval()
    base.fuse(verbose=False)
    base.requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    h = Posts().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(h).requires_grad_(False).eval()
    im, pts, _ = cache("train")
    valid = cache("val")
    torch.backends.cudnn.allow_tf32 = True
    assert len(im) == 678 and len(valid[0]) == 54
    opt = torch.optim.AdamW(h.parameters(), lr=0.0018, weight_decay=0.01, fused=True)
    batch = 24
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.002,
        epochs=epochs,
        steps_per_epoch=math.ceil(len(im) / batch),
        pct_start=0.07,
        div_factor=10,
        final_div_factor=25,
    )
    best = -1
    step = 0
    start = time.time()
    print(
        "ready",
        len(im),
        len(valid[0]),
        sum(p.numel() for p in h.parameters()),
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        h.train()
        losses = []
        for ids in torch.randperm(len(im), device="cuda").split(batch):
            x, xy, vis = augment(im[ids].float() / 255, pts[ids].float())
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    f = features(base, x.contiguous(memory_format=torch.channels_last))
                z = h(*f)
            loss = h.loss(z, xy, vis)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(), 10.0)
            opt.step()
            schedule.step()
            losses.append(loss.detach())
            step += 1
            with torch.no_grad():
                decay = min(0.968, step / (step + 10))
                for a, b in zip(ema.state_dict().values(), h.state_dict().values()):
                    if a.is_floating_point():
                        a.lerp_(b, 1 - decay)
        res = evaluate(ema, base, valid)
        res.update(
            epoch=epoch,
            loss=float(torch.stack(losses).mean()),
            elapsed=round(time.time() - start, 1),
        )
        score = res["f6"] + 0.3 * res["f3"] + 0.1 * res["f10"] - 0.006 * res["median"]
        print(json.dumps(res), flush=True)
        if not math.isfinite(res["loss"]):
            raise ValueError("nonfinite loss")
        if score > best or epoch == epochs:
            state = dict(model=ema.state_dict(), metrics=res, seed=seed, epochs=epochs)
            if score > best:
                torch.save(state, save / "tmp.pt")
                os.replace(save / "tmp.pt", save / "best.pt")
                best = score
            if epoch == epochs:
                torch.save(state, save / "last.pt")
    print("finished", save, flush=True)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
