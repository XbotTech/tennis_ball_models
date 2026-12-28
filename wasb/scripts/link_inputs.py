"""Attach only model inputs, with no links from training output directories to old runs."""
from pathlib import Path
import os
import shutil

root = Path(__file__).resolve().parents[1]
source = Path(os.environ.get("WASB_ROOT", "/mnt/data_7t/xiaoshu/code/ball_detect")).expanduser().resolve()
if not source.is_dir() or source == root:
    raise SystemExit(f"Set WASB_ROOT to the directory containing data/ and runs/: {source}")


def attach(src, dest=None, *, copy=False, optional=False):
    p, d = source / src, root / (dest or src)
    if not p.exists():
        if optional:
            return
        raise FileNotFoundError(p)
    if d.is_symlink() or d.exists():
        if d.samefile(p) or (copy and d.is_file() and not d.is_symlink()):
            return
        raise FileExistsError(f"Existing path preserved: {d}")
    d.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(p, d)
    else:
        d.symlink_to(p, target_is_directory=p.is_dir())


for split in ["train", "val"]:
    attach("data/tennis_640x360_refine/" + split)
for folder in ["tennis", "tennis_512x288", "tennis_640x360"]:
    attach("data/" + folder, optional=folder != "tennis_640x360")
for scoring in ["tmp/train_difficulty_v2.json", "data/tennis_640x360_refine/train_difficulty_v2.json",
                "data/tennis_640x360_refine/train_difficulty_refine_v3.json"]:
    attach(scoring, copy=True, optional=True)
attach("tmp/weights/wasb_tennis_best.pth.tar", optional=True)
for path in [
    "wasb_640_refine_wbce/best_center_r4.pt",
    "wasb_640_refine_fullmatch_261223_ftA_motion_pos125/best_center_r4.pt",
    "wasb_640_refine_fullmatch_261223_ftA/best_center_r4.pt",
    "wasb_640_official_adamw40/best_f1.pt",
    "wasb_640_qat/best_f1.pt", "wasb_640_qat_v2/best_f1.pt",
    "wasb_640_official_adamw40_v2/best_f1.pt",
    "wasb_512_v4_finetune/best.pt", "wasb_rectifier_seq16_v5_contig/best.pt",
    "fullmatch_audit_1227/official_zero_motion.pth.tar",
    "fullmatch_audit_1227/reviewed5", "rectifier_data",
]:
    attach("runs/tennis/" + path, "inputs/" + path, optional=path not in
           ("wasb_640_refine_wbce/best_center_r4.pt", "fullmatch_audit_1227/reviewed5"))
# Historical evaluation records only. Neither scripts nor new outputs go here.
for path in ["fullmatch_ft_a_1227/E", "fullmatch_ft_a_1227/H", "wasb_overnight_1223/A",
             "wasb_overnight_1223/T", "fullmatch_ft_a_1227/result_H/sweep.csv"]:
    attach("runs/tennis/" + path, "inputs/reference/" + path, optional=True)
attach("tmp/reeval_pt_K9VWeViD", "inputs/reference/frames", optional=True)
for tag in ("I_negpeak", "J_splitdiff", "K_weakpeak", "L_5in3out"):
    name = "wasb_640_fullmatch_ftA_" + tag
    attach("runs/tennis/" + name, "inputs/previous/" + name, optional=True)
print(f"Input root: {source}\nOutput root: {root / 'runs'}")
