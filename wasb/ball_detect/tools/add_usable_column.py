#!/usr/bin/env python3
"""给已有 Labels.csv 追加帧级 ``usable`` 列（缺省 1，1=参与训练，0=跳过）。

训练端（WasbDataset skip_unusable=True）会跳过“窗口内任一帧 usable=0”的
center 样本；评测默认不跳过。缺列等价于全 1，因此旧数据不迁移也能用。

用法::

    python -m ball_detect.tools.add_usable_column --root data/tennis_512x288 --dry-run
    python -m ball_detect.tools.add_usable_column --root data/tennis_512x288
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def find_labels(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name.lower() in ("labels.csv", "label.csv"):
            yield p


def main():
    ap = argparse.ArgumentParser(description="给 Labels.csv 追加 usable 列")
    ap.add_argument("--root", required=True)
    ap.add_argument("--value", default="1", help="追加的默认值（默认 1）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    n_files = n_rows = n_skip = 0
    for lp in find_labels(root):
        rows = list(csv.reader(open(lp, newline="", encoding="utf-8")))
        if not rows:
            continue
        header, body = rows[0], rows[1:]
        if any((h or "").strip().lower() == "usable" for h in header):
            n_skip += 1
            continue
        n_files += 1
        n_rows += len(body)
        if args.dry_run:
            continue
        with open(lp, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(header + ["usable"])
            for r in body:
                if len(r) < len(header):
                    r = r + [""] * (len(header) - len(r))
                wr.writerow(r + [args.value])
    print(f"files={n_files} rows={n_rows} already_have={n_skip} "
          f"dry_run={args.dry_run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
