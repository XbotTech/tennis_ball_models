import os, sys, json, hashlib
from pathlib import Path
from collections import Counter

M = Path(os.environ["M"])
Y = Path(os.environ["Y"])
D = M / "data"
sys.path.insert(0, str(M / "train"))
from materialize_posts import read, reviews, labels_line, B

orig = {r["n"]: r for r in read(D / "current_snapshot.json")}
rows = read(Y / "snapshot.json")
assert len(rows) == len({r["n"] for r in rows}) == 732
assert set(r["n"] for r in rows) == set(
    k for k, v in orig.items() if v["split"] in ("train", "val")
)
assert not set(r["sha"] for r in rows if r["split"] == "train") & set(
    r["sha"] for r in rows if r["split"] == "val"
)
manifest = {r["n"]: r for r in read(Y / "manifest.json")["rows"]}
counts = Counter()
audit = {}
for a in rows:
    n = a["n"]
    s = a["split"]
    r = manifest[n]
    gt = orig[n]
    assert s == r["split"] == gt["split"] and gt["sha"] == a["sha"] == r["sha"]
    e = reviews(r)
    assert (
        e is not None
        and a["net_post_status"] == "reviewed"
        and a["points"] == {**gt["points"], **e}
    )
    assert a == read(Y / "annotations" / s / (r["id"] + ".json"))
    for k, v in e.items():
        assert 0 <= v[0] < a["wh"][0] and 0 <= v[1] < a["wh"][1]
        counts[s + "_visible_" + k] += 1
    counts[s + "_images"] += 1
    counts[s + "_invisible"] += 2 - len(e)
    counts[s + "_adjusted_images"] += int(e != r["suggested"])
    audit[r["name"]] = hashlib.sha256(
        (B / "annotations" / (r["name"] + ".json")).read_bytes()
    ).hexdigest()
    labs = list((Y / "dataset/labels" / s).glob(r["id"] + "_*.txt"))
    assert labs
    for p in labs:
        assert (Y / "dataset/images" / s / (p.stem + ".jpg")).is_file()
        prefix = (D / "dataset/labels" / s / p.name).read_bytes()
        flip = int(p.stem.split("_")[-1]) % 2
        assert (
            p.read_bytes()
            == prefix
            + "".join(
                labels_line(int(k), v, r["wh"], flip) for k, v in sorted(e.items())
            ).encode()
        )
        counts[s + "_yolo"] += 1
    if n == 257:
        assert a["points"]["15"] == [898, 683.5] and a["points"]["17"] == [
            906.18,
            633.4,
        ]
print(counts)
Path("audit.json").write_text(json.dumps(dict(counts=counts, hashes=audit), indent=2))
