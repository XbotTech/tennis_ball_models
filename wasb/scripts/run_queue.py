"""Run fresh WASB configs sequentially on explicitly selected GPUs."""
import argparse
import fcntl
import os
from pathlib import Path
import time

import yaml
from ball_detect.tools.wasb_idle_train import launch, snapshot

ROOT = Path(__file__).resolve().parents[1]


def validate(path):
    path = path.resolve(strict=True)
    blob = path.read_bytes()
    cfg = yaml.safe_load(blob)
    run = (ROOT / cfg["output"]["project"] / cfg["output"]["name"]).resolve()
    if not run.is_relative_to(ROOT / "runs") or run == ROOT / "runs":
        raise ValueError(f"Expected an output below {ROOT / 'runs'}: {run}")
    if (run / "launched.json").exists() or any(run.glob("*.pt")):
        raise FileExistsError(f"Choose a fresh output.name for {run}")
    if (run / "config.yaml").exists() and (run / "config.yaml").read_bytes() != blob:
        raise FileExistsError(f"Output config already differs: {run}")
    model = cfg["model"]
    for f in (model.get("init_from") or model.get("pretrained"),
              *cfg["data"]["trainset"], *cfg["data"]["valset"]):
        if f and not (ROOT / f).exists():
            raise FileNotFoundError(f)
    print(f"{path.name} -> {run}")
    return path, run, blob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    ids = [int(i) for i in args.gpus.split(",")]
    if len(ids) != len(set(ids)) or min(ids) < 0:
        parser.error("GPU IDs must be distinct and non-negative")
    jobs = [validate(p) for p in args.configs]
    if len(set(r for _, r, _ in jobs)) != len(jobs):
        parser.error("Use distinct output directories")
    if args.dry_run:
        return
    (ROOT / "runs").mkdir(exist_ok=True)
    with (ROOT / "runs/queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cfg, run, blob in jobs:
            print(f"Waiting for GPUs {ids}")
            while True:
                rows = snapshot()
                by_index = {r["index"]: k for k, r in rows.items()}
                devices = [by_index[i] for i in ids]
                if all(rows[d]["idle"] for d in devices):
                    rows = snapshot()
                    if all(rows[d]["idle"] for d in devices):
                        break
                time.sleep(5)
            if validate(cfg)[1:] != (run, blob):
                raise RuntimeError(f"Config changed during wait: {cfg}")
            run.mkdir(parents=True, exist_ok=True)
            staged = run / "config.yaml"
            if not staged.exists():
                with staged.open("xb") as stream:
                    stream.write(blob)
            rc = launch(staged, run, devices, rows)
            if rc:
                raise SystemExit(rc)


if __name__ == "__main__":
    main()
