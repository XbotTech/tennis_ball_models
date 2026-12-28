"""Wait for idle GPUs and run a single WASB job. No process termination or GPU reservation."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=8)


def snapshot():
    gpu = smi("--query-gpu=index,uuid,utilization.gpu,memory.used", "--format=csv,noheader,nounits")
    jobs = smi("--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits")
    active = {uid.strip() for uid, pid in csv.reader(jobs.splitlines()) if int(pid) > 0}
    # pmon also includes graphics contexts. Require an explicit report for each GPU.
    pmon = smi("pmon", "-c", "1", "-s", "m")
    busy, seen = set(), set()
    for row in pmon.splitlines():
        parts = row.split()
        if not parts or parts[0].startswith("#"):
            continue
        index = int(parts[0])
        seen.add(index)
        if parts[1] != "-":
            busy.add(index)
    rows = {}
    for idx, uid, util, mb in csv.reader(gpu.splitlines(), skipinitialspace=True):
        idx = int(idx)
        if not uid.startswith("GPU-") or idx not in seen:
            continue
        util, mb = int(util), int(mb)
        rows[uid] = dict(index=idx, used_mb=mb, util=util, active=uid in active or idx in busy,
                         idle=uid not in active and idx not in busy and util == 0 and 0 <= mb <= 128)
    if not rows:
        raise ValueError("No complete GPU samples")
    return rows


class IdleWindow:
    def __init__(self, seconds=900, max_gap=32):
        self.seconds = seconds
        self.max_gap = max_gap
        self.start = {}
        self.last = None

    def sample(self, now, rows):
        if self.last is not None and (now - self.last > self.max_gap or now < self.last):
            self.start.clear()
        self.last = now
        self.start = {k: self.start.get(k, now) for k, v in rows.items() if v["idle"]}
        for key, v in rows.items():
            v["idle_seconds"] = int(now - self.start.get(key, now))
        return sorted((k for k in self.start if now - self.start[k] >= self.seconds),
                      key=lambda k: (self.start[k], rows[k]["index"]))


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def launch(config, run, ids, rows):
    cmd = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
           f"--nproc-per-node={len(ids)}", "--module", "ball_detect.engine.train_wasb",
           "--config", str(config)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(ids), PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               WASB_DDP_TIMEOUT_MIN="90", PYTHONDONTWRITEBYTECODE="1")
    state = dict(started=stamp(), gpu_indices=[rows[i]["index"] for i in ids], gpu_uuids=ids,
                 command=cmd, status="starting")
    # Exclusive marker prevents relaunch after a reboot, a duplicate watcher or a job failure.
    with (run/"launched.json").open("x") as f:
        json.dump(state, f, indent=2)
    print(stamp(), state, flush=True)
    atomic(run/"status.json", state)
    with (run/"train.log").open("a") as f:
        child = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        state.update(status="running", pid=child.pid)
        atomic(run/"status.json", state)
        code = child.wait()
    state.update(status="completed" if code == 0 else "failed", exit_code=code, finished=stamp())
    atomic(run/"status.json", state)
    print(stamp(), state, flush=True)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    if args.probe:
        print(json.dumps(snapshot(), indent=2))
        return 0
    cfg = yaml.safe_load(args.config.read_text())
    out = cfg["output"]
    run = Path(out["project"]) / out["name"]
    run.mkdir(exist_ok=True, parents=True)
    lock = (run/"watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run/"launched.json").exists() or any(run.glob("*.pt")):
        print("Existing launch or checkpoint. No duplicate launch.", flush=True)
        return 0
    window = IdleWindow()
    last = None
    last_print = -1e6
    while True:
        try:
            rows = snapshot()
            now = time.monotonic()
            eligible = window.sample(now, rows)
            if len(eligible) >= 4:
                # Re-read processes, usage and memory immediately before torchrun.
                rows = snapshot()
                eligible = window.sample(time.monotonic(), rows)
                if len(eligible) >= 4:
                    if any(run.glob("*.pt")):
                        raise FileExistsError("Checkpoint appeared while waiting")
                    return launch(args.config, run, eligible[:4], rows)
            state = dict(status="waiting", checked=stamp(), pid=os.getpid(), required_gpus=4,
                         idle_required_seconds=window.seconds, devices=rows)
            idle = tuple(v["index"] for v in rows.values() if v["idle"])
            if idle != last or now - last_print >= 300:
                print(stamp(), "idle", idle, "eligible", len(eligible), flush=True)
                last, last_print = idle, now
        except (subprocess.SubprocessError, ValueError, IndexError, csv.Error, OSError) as e:
            if (run/"launched.json").exists() or isinstance(e, FileExistsError):
                raise
            window.sample(time.monotonic(), {})
            state = dict(status="waiting", checked=stamp(), sampling_error=str(e))
            print(stamp(), "reset timers", e, flush=True)
        atomic(run/"status.json", state)
        time.sleep(10)


if __name__ == "__main__":
    sys.exit(main())
