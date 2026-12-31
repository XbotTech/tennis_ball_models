import json, os, time, hashlib
from pathlib import Path
import numpy as np, torch, cv2
from concurrent.futures import ThreadPoolExecutor
from predict18 import original, decode_base, decode_posts, session

torch.set_num_threads(2)
cv2.setNumThreads(1)
M, Y = [Path(os.environ[k]) for k in ("M", "Y")]
D = Path(os.environ.get("COURT_VALIDATION_DATA", M / "data/validation_598"))


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


sel = read("selection.json")
base = M / "models/court_best.onnx"
assert (
    sha(base) == sel["base"]
    and sha(Path("court18.onnx")) == sel["onnx"]
)
rows = [a for a in read(Y / "snapshot.json") if a["split"] == "val"]
rows += [a for a in read(M / "data/current_snapshot.json") if a["split"] == "monitor"]
for f in sorted((D / "review_v26/source").glob("*.json")):
    a = read(f)
    p = (
        D
        / ("bench_v22_231" if a["v"] <= 77 else "fullmatch_8768")
        / "frames"
        / (a["id"] + ".bmp")
    )
    rows.append(dict(file=str(p), n=a["id"], split="web", title=a["file"]))
for j, (i, _) in enumerate(read(D / "color_v2_261227/codecdet.json")):
    rows.append(
        dict(
            file=str(D / "color_v2_261227/codec" / f"{j}.bmp"),
            n=j,
            split="synthetic",
            title=i[1],
        )
    )
assert len(rows) == 598
old = session(base, True)
new = session("court18.onnx", gpu=True)
jit = torch.jit.load("court18.torchscript.pt", map_location="cuda").eval()


def prep(a):
    im = cv2.imread(a["file"])
    return im.shape, original.preprocess(im)


def pts(k):
    return {str(p["id"]): [p["x"], p["y"]] for p in k}


rec = []
with torch.no_grad(), ThreadPoolExecutor(4) as pool:
    for i, (a, (shape, (x, s, pad))) in enumerate(zip(rows, pool.map(prep, rows))):
        times = []
        res = {}
        for tag, model in (
            [("old", old), ("new", new)] if i % 2 == 0 else [("new", new), ("old", old)]
        ):
            t = time.perf_counter()
            res[tag] = model.run(None, {"images": x})
            times.append((tag, (time.perf_counter() - t) * 1000))
        y0 = res["old"][0][0]
        y = res["new"][0][0]
        post = res["new"][1][0]
        before = decode_base(y0, shape, s, pad)
        after = decode_base(y, shape, s, pad)
        extra = decode_posts(post, shape, s, pad)
        h, w = shape[:2]
        inf = dict(
            n=a["n"],
            split=a["split"],
            kind=a.get("kind"),
            name=a["title"],
            wh=[w, h],
            orig=pts(before),
            now=pts(after),
            tops=pts(extra),
            raw_posts=post.tolist(),
            exact=bool(np.array_equal(y0, y)),
            identical=before == after,
            ms=dict(times),
            gt=a.get("points", {}),
        )
        if a["split"] == "val":
            yt, pt = jit(torch.from_numpy(x).cuda())
            inf["jit_posts"] = pts(decode_posts(pt.cpu().numpy()[0], shape, s, pad))
            inf["jit_base"] = pts(decode_base(yt.cpu().numpy()[0], shape, s, pad))
        rec.append(inf)
        if i % 100 == 0:
            print(i, inf["identical"], inf["exact"], flush=True)
Path("predictions.json").write_text(
    json.dumps(rec, ensure_ascii=False, allow_nan=False)
)


def score(sub, key, ids):
    gt = pred = 0
    errors = []
    bad = []
    miss = fp = 0
    for r in sub:
        for k in map(str, ids):
            g = r["gt"].get(k)
            p = r[key].get(k)
            gt += int(g != None)
            pred += int(p != None)
            if p and g:
                e = float(np.linalg.norm(np.subtract(p, g)) * 1280 / r["wh"][0])
                errors.append(e)
                if e > 6:
                    bad.append([r["n"], k, round(e, 3)])
            elif p:
                bad.append([r["n"], k, "FP"])
                fp += 1
            elif g:
                bad.append([r["n"], k, "miss"])
                miss += 1
    ans = dict(
        gt=gt,
        pred=pred,
        miss=miss,
        extra=fp,
        median=float(np.median(errors)),
        p90=float(np.percentile(errors, 90)),
        worst=max(errors),
        bad=bad,
    )
    for t in (3, 6, 10):
        tp = sum(e <= t for e in errors)
        ans["tp" + str(t)] = tp
        ans["f" + str(t)] = 2 * tp / (gt + pred)
    return ans


report = {}
for kind in ["val", "tsm", "full", "monitor", "web", "synthetic", "all"]:
    v = [r for r in rec if kind == "all" or kind in (r["kind"], r["split"])]
    d = report[kind] = dict(
        n=len(v),
        raw_equal=sum(r["exact"] for r in v),
        decoded_equal=sum(r["identical"] for r in v),
        changed=[r["n"] for r in v if not r["identical"]],
    )
    if kind in ("val", "tsm", "full", "monitor"):
        for tag in ("orig", "now"):
            d[tag] = score(v, tag, range(1, 17))
        if kind != "monitor":
            for tag in ("tops", "jit_posts"):
                d[tag] = score(v, tag, [17, 18])
            d["jit_base"] = score(v, "jit_base", range(1, 17))
            for k in [17, 18]:
                d[str(k)] = score(v, "tops", [k])
    if kind == "all":
        for k in ("old", "new"):
            d[k + "_ms"] = float(np.median([r["ms"][k] for r in v[10:]]))
    print(
        kind,
        d["n"],
        d["raw_equal"],
        d["decoded_equal"],
        [
            round(d[k]["f6"] * 100, 3)
            for k in ("orig", "now", "tops", "jit_posts", "jit_base", "17", "18")
            if k in d
        ],
    )
print("val tops", report["val"]["tops"], "all", str(report["all"])[:250])
Path("validation.json").write_text(json.dumps(report, indent=2))
