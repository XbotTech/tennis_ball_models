"""CPU check for the standalone WASB checkout. No training artifacts are updated."""
from pathlib import Path
import sys
import torch
import yaml
import ball_detect
from ball_detect.engine.train_wasb import WasbWrapper
from ball_detect.datasets.wasb import WasbDataset, find_clips
from ball_detect.models.deploy import load_hrnet_for_deploy
from ball_detect.models.losses.wbce import wbce_loss

root = Path(__file__).resolve().parent
cfg = yaml.safe_load((root / "configs/tennis/wasb_640_fullmatch_ftA_I_negpeak.yaml").read_text())
torch.set_num_threads(2)
for name, module in list(sys.modules.items()):
    if name == "ball_detect" or name.startswith("ball_detect."):
        f = getattr(module, "__file__", None)
        if f is not None and not Path(f).resolve().is_relative_to(root):
            raise ImportError(f"{name} resolved outside this checkout: {f}")
for f in cfg['data']['trainset'] + cfg['data']['valset'] + [cfg['model']['init_from']]:
    if not (root / f).exists():
        raise FileNotFoundError(f"{f} missing. See ./wasb link")
clip = root / cfg["data"]["trainset"][-1]
ds = WasbDataset(find_clips([str(clip)]), height=360, width=640, halfpixel=True,
                 target_type="binary", target_radius=2.5, horizontal_flip_p=0,
                 skip_unusable=True, require_consecutive=True)
i = next(i for i, (ci, c) in enumerate(ds._samples) if ds._clips[ci]["labels"][c][0])
x, y = ds[i]
assert x.shape == (9, 360, 640) and y.shape == (3, 360, 640)
net = WasbWrapper(load_hrnet_for_deploy(root / cfg['model']['init_from'])).train()
# Exercise a backward pass on a real positive crop, with no optimizer update.
cy, cx = torch.where(y[1] > 0)
a = min(max(int(cy[0]) - 48, 0), 264)
b = min(max(int(cx[0]) - 80, 0), 480)
crop = (None, slice(None), slice(a, a+96), slice(b, b+160))
loss = wbce_loss(net(x[crop]), y[crop])
loss.backward()
grad = net.hrnet.conv1.weight.grad
assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad.abs().sum() > 0
print("WASB CPU forward/backward OK", ball_detect.__file__, "loss", float(loss.detach()))
print("Outputs", root / "runs")
