"""Recover standard, motion and extra-context HRNet variants from existing checkpoints."""
from .backbones.hrnet import HRNet


def from_state(state, *, frames_in=None, frames_out=None, **kwargs):
    state = {k.removeprefix("module.").removeprefix("hrnet."): v for k, v in state.items()}
    channels = state["conv1.weight"].shape[1]
    outputs = state["final_layers.0.weight"].shape[0]
    rgb, extra = divmod(channels, 3)
    if extra and rgb != 3:
        raise ValueError(f"Unsupported motion layout: {channels} channels")
    if frames_in not in (None, rgb) or frames_out not in (None, outputs):
        raise ValueError(f"Expected {frames_in}/{frames_out}, checkpoint uses {rgb}/{outputs}")
    model = HRNet(rgb, outputs, residual_input=extra > 0, split_residual=extra == 2, **kwargs)
    model.load_state_dict(state, strict=True)
    return model
