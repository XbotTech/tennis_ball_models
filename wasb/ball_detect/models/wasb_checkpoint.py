"""Recover standard, motion and extra-context HRNet variants from existing checkpoints."""
from .backbones.hrnet import HRNet


def from_state(state, *, frames_in=None, frames_out=None, **kwargs):
    state = {k.removeprefix("module.").removeprefix("hrnet."): v for k, v in state.items()}
    channels = state["conv1.weight"].shape[1]
    outputs = state["final_layers.0.weight"].shape[0]
    rgb, extra = divmod(channels, 3)
    if extra and rgb != 3 and (rgb, extra) not in ((5, 1), (7, 1)):
        raise ValueError(f"Unsupported motion layout: {channels} channels")
    if frames_in not in (None, rgb) or frames_out not in (None, outputs):
        raise ValueError(f"Expected {frames_in}/{frames_out}, checkpoint uses {rgb}/{outputs}")
    fusion = "motion_stem.0.weight" in state
    branch = "fusion" if fusion else "shallow" if "shallow_skip.weight" in state else ""
    if "temporal_stem.encode.0.weight" in state:
        branch = "temporal_multi" if "temporal_down.0.weight" in state else "temporal"
    if "motion_attention.encoder.0.weight" in state:
        kwargs.setdefault("motion_attention","raw" if "motion_attention.raw_pairs" in state else "low")
    model = HRNet(rgb, outputs, residual_input=extra > 0 or fusion, split_residual=extra == 2,
                  feature_branch=branch, auxiliary_heatmap="aux_head.weight" in state, **kwargs)
    model.load_state_dict(state, strict=True)
    return model
