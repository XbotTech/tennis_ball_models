"""Export the isolated 18-point snapshot. A reviewed export excludes pending records."""

import argparse, json, os, shutil, hashlib, yaml
from pathlib import Path
from collections import Counter

NS = "netposts_1718_20261228"
ROOT = Path(__file__).resolve().parents[1]
M = Path(os.environ.get("M", ROOT))
B = (
    Path(os.environ.get("B", "/mnt/data_7t/chenpeng/project/tools/Tennis-Ball_data"))
    / "court/tennis"
)


def read(p):
    return json.loads(p.read_bytes())


def write(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x") as f:
        json.dump(d, f, ensure_ascii=False, indent=1, allow_nan=False)


def reviews(r):
    # This review task stores two independent slots in its own server folder.
    path = B / "annotations" / (r["name"] + ".json")
    if not path.exists():
        return None
    a = read(path)
    assert a["image"] == r["name"] and [a["width"], a["height"]] == r["wh"]
    if not a["points"]:
        return None
    assert set(a["points"]) == {"1", "2"}
    return {str(int(k) + 16): v for k, v in a["points"].items() if v != [-1, -1]}


def labels_line(k, xy, wh, mirror):
    w, h = wh
    s = min(768 / w, 448 / h)
    x = xy[0] * s + (768 - round(w * s)) // 2
    y = xy[1] * s + (448 - round(h * s)) // 2
    if mirror:
        k, x = 35 - k, 768 - x
    x0, x1 = max(0, x - 12), min(768, x + 12)
    y0, y1 = max(0, y - 12), min(448, y + 12)
    return f"{k - 1} {(x0 + x1) / 1536} {(y0 + y1) / 896} {(x1 - x0) / 768} {(y1 - y0) / 448} {x / 768} {y / 448} 2\n"


def build(manifest, target, initial=False):
    source = M / "data"
    target = target.absolute()
    gt = read(source / "current_snapshot.json")
    rows = read(manifest)["rows"]
    assert {r["n"] for r in rows} == {
        a["n"] for a in gt if a["split"] in ("train", "val")
    } and len(rows) == 732
    out = []
    prepared = []
    for r in rows:
        a = gt[r["n"]]
        assert (
            r["name"].startswith(NS + "/" + a["split"] + "/") and ".." not in r["name"]
        )
        assert (
            r["sha"] == a["sha"]
            and r["image"] == a["name"]
            and r["points"] == a["points"]
            and a["wh"] == r["wh"]
        )
        assert r["split"] == a["split"] and set(r["suggested"]) <= {"17", "18"}
        extra = r["suggested"] if initial else reviews(r)
        if extra is None:
            continue
        assert all(
            0 <= x < r["wh"][0] and 0 <= y < r["wh"][1] for x, y in extra.values()
        )
        if len(extra) == 2:
            assert extra["17"][0] < extra["18"][0]
        prepared.append((r, a, extra))
    if not prepared:
        raise ValueError("No approved samples yet")
    target.mkdir()
    shutil.copyfile(manifest, target / "manifest.json")
    if initial:
        (target / "reviews").symlink_to(B / "annotations" / NS)
    for split in ["train", "val"]:
        for key in ["images", "annotations", "dataset/images", "dataset/labels"]:
            (target / key / split).mkdir(parents=True)
    for r, a, extra in prepared:
        split = a["split"]
        stem = r["id"]
        orig = Path(a["file"])
        linked = target / "images" / split / (stem + orig.suffix)
        assert hashlib.sha256(orig.read_bytes()).hexdigest() == r["sha"]
        linked.symlink_to(os.path.relpath(orig, linked.parent))
        item = dict(
            a,
            file=str(linked),
            points={**a["points"], **extra},
            net_post_status="pending" if initial else "reviewed",
            net_post_visible={k: k in extra for k in ("17", "18")},
            review_id=r["name"],
        )
        out.append(item)
        write(target / "annotations" / split / (stem + ".json"), item)
        base = source / "dataset"
        labels = sorted((base / "labels" / split).glob(stem + "_*.txt"))
        assert labels
        for lab in labels:
            mir = int(lab.stem.split("_")[-1]) % 2
            pic = base / "images" / split / (lab.stem + ".jpg")
            assert pic.is_file()
            dst = target / "dataset/images" / split / pic.name
            dst.symlink_to(os.path.relpath(pic, dst.parent))
            body = lab.read_bytes()
            assert body.endswith(b"\n")
            append = "".join(
                labels_line(int(k), v, a["wh"], mir) for k, v in sorted(extra.items())
            )
            (target / "dataset/labels" / split / lab.name).write_bytes(
                body + append.encode()
            )
    cfg = yaml.safe_load((source / "data.yaml").read_bytes())
    assert len(cfg["names"]) == 16 and cfg["kpt_shape"] == [1, 3]
    for k in [16, 17]:
        cfg["names"][k] = f"point_{k + 1}"
        cfg["kpt_names"][k] = [f"point_{k + 1}"]
    cfg["path"] = str(target / "dataset")
    (target / "data.yaml").write_text(yaml.safe_dump(cfg))
    write(target / "snapshot.json", out)
    info = {
        "review_state": "pending" if initial else "reviewed",
        "images": Counter(a["split"] for a in out),
        "pairs": Counter(
            a["split"] for a in out if all(a["net_post_visible"].values())
        ),
        "points": sum(sum(a["net_post_visible"].values()) for a in out),
        "yolo": Counter(
            lab.parent.name for lab in (target / "dataset/labels").glob("*/*.txt")
        ),
    }
    write(target / "stats.json", info)
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--manifest", type=Path, default=M / "data/net18_posts/manifest.json"
    )
    parser.add_argument(
        "--initial",
        action="store_true",
        help="Include draft suggestions. Default exports only explicitly reviewed rows.",
    )
    args = parser.parse_args()
    os.umask(0o077)
    build(args.manifest, args.output, args.initial)
