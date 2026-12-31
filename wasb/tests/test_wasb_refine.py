"""Regression checks for the refined WASB training recipe and idle launcher."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

from ball_detect.datasets.wasb import WasbDataset
from ball_detect.engine.infer_heatmap import process_video
from ball_detect.engine.train_wasb import _eligible_center
from ball_detect.evaluation.heatmap_metrics import BallMetrics
from ball_detect.models.postprocessors.consensus import center_metrics
from ball_detect.tools import wasb_idle_train as idle


def test_localization_misses_and_precision_budget():
    m = BallMetrics()
    for x in [(2, 0), (4, 0), (4.01, 0), None]:
        m.add(x, x is not None, (0, 0), True)
    m.add((0, 0), True, None, False)
    s = m.summary()
    assert s["r2"] == .25 and s["r4"] == .5 and s["recall"] == 2/3
    assert not _eligible_center(s, dict(center_max_neg_fp_rate=.1))
    assert not _eligible_center(s, dict(center_min_precision=.98))
    assert _eligible_center(s, dict(center_min_precision=.5))


def test_consensus_uses_same_frame_without_changing_existing_points():
    def r(clip, frame, j, x, conf):
        return dict(clip=clip, frame=frame, j=j, gt=(10, 0), gt_vis=True,
                    pred=(x, 0) if x is not None else None, conf=conf)
    center = r(1, 3, 1, None, 0)
    early = r(1, 3, 2, 10, .8)
    late = r(1, 3, 0, 14, .7)
    raw, filled = center_metrics([center, early, late], 4)
    assert raw.fn == 1 and filled.tp == 1 and filled.mde == 0
    for mismatch in (dict(clip=2), dict(frame=2), dict(pred=(15, 0))):
        assert center_metrics([center, early, dict(late, **mismatch)], 4)[1].fn == 1
    assert center_metrics([dict(center, pred=(22,0)), early, late], 4)[1].fp1 == 1
    assert center_metrics([center, early, late], 0)[1].fn == 1


def test_real_window_indices_and_pre_tracker_fallback():
    class Model:
        geometry = dict(width=64, height=64, halfpixel=True)
        consensus_radius = 4
        step = -1

        def __call__(self, x):
            self.step += 1
            y = torch.full((1,3,64,64), -10.)
            if self.step == 1:
                y[0,2,32,33] = 8.
            if self.step == 3:
                y[0,0,32,32] = 5.
            return {0: y}

    with TemporaryDirectory() as d, patch("ball_detect.engine.infer_heatmap.imageio.get_writer"):
        root = Path(d)
        for i in range(5):
            assert cv2.imwrite(str(root/f"{i:04d}.png"),np.zeros((64,64,3),np.uint8))
        for radius, expected in ((None, "33.00"), (0, "")):
            path = root/"results.csv"
            process_video(Model(),root,root/"out.mp4","cpu",use_track=False,fill_gaps=False,
                          protocol="center",consensus_radius=radius,pred_csv=path)
            rows = list(csv.DictReader(path.read_text().splitlines()))
            assert [r["x"] for r in rows] == ["","",expected,"",""]


def test_gap_filter_respects_filename_and_usability():
    with TemporaryDirectory() as d:
        root = Path(d)
        (root/"frames").mkdir()
        lines = ["file name,visibility,x-coordinate,y-coordinate,usable"]
        for i in (1,2,3,5,6,7,8):
            assert cv2.imwrite(str(root/f"frames/{i:04d}.png"), np.zeros((32,64,3),np.uint8))
            lines.append(f"{i:04d}.png,1,20,20,{int(i!=8)}")
        (root/"Labels.csv").write_text("\n".join(lines)+"\n")
        ds = WasbDataset([root],require_consecutive=True,skip_unusable=True)
        assert ds.gapped_windows == 2 and ds._samples == [(0,1),(0,4)]


def test_idle_window_restart_missing_single_busy_and_overdue_poll():
    w = idle.IdleWindow()
    def sample(t, busy=()):
        return w.sample(t,{i:dict(idle=i not in busy,index=i) for i in range(4)})
    for t in range(0,900,10):
        assert sample(t,(1,) if t==300 else ()) == []
    assert sample(900) == [0,2,3]
    for t in range(910,1210,10):
        assert len(sample(t))==3
    assert len(sample(1210)) == 4
    assert not sample(1250)
    assert not w.sample(1260,{})
    assert not sample(1270)


def test_idle_reject_zero_util_with_process_or_reserved_memory():
    replies = ["0, GPU-a, 0, 1\n1, GPU-b, 0, 2\n2, GPU-c, 0, 222\n3, GPU-d, 0, 3\n",
               "GPU-a, 44\n", "0 44 C\n1 45 G\n2 - -\n3 - -\n"]
    with patch.object(idle,"smi",side_effect=replies):
        assert [k for k,v in idle.snapshot().items() if v["idle"]] == ["GPU-d"]


def test_launch_is_single_use_and_selects_only_requested_cards():
    with TemporaryDirectory() as d, patch.object(idle.subprocess,"Popen") as popen:
        popen.return_value = MagicMock(pid=1)
        popen.return_value.wait.return_value = 0
        run = Path(d)
        ids = ["GPU-a","GPU-c","GPU-e","GPU-f"]
        rows = {k:dict(index=i) for i,k in enumerate(ids)}
        assert idle.launch(run/"cfg.yaml",run,ids,rows) == 0
        assert popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ",".join(ids)
        assert "--nproc-per-node=4" in popen.call_args.args[0]
        assert json.loads((run/"status.json").read_text())["status"] == "completed"
        try:
            idle.launch(run/"cfg.yaml",run,ids,rows)
        except FileExistsError:
            pass
        else:
            raise AssertionError("duplicate launch")
        assert popen.call_count == 1


def test_weighted_wbce_positive_side_only():
    from ball_detect.models.losses.wbce import wbce_loss
    y = torch.tensor([[[[0., 1.]]]])
    p = torch.tensor([[[[.25, .2]]]],requires_grad=True)
    before = torch.autograd.grad(wbce_loss(p,y),p)[0]
    after = torch.autograd.grad(wbce_loss(p,y,positive_weight=1.5),p)[0]
    torch.testing.assert_close(after, before * torch.tensor([1.,1.5]))


def test_local_tversky_and_negative_frames():
    from ball_detect.models.losses import tversky_loss
    y = torch.zeros(1,3,5,5)
    y[0,1,0,0] = 1.
    p = torch.zeros_like(y)
    p[0,1,0,0] = .75
    p[0,1,0,1] = .5
    p[0,1,4,4] = .95
    p[0,0,0,0] = .9
    p.requires_grad_(True)
    v = tversky_loss(p,y,alpha=.3,beta=.7,window=3)
    assert abs(v.item() - (1 - .751 / (.751 + .3 * .5 + .7 * .25))) < 1e-6
    g = torch.autograd.grad(v,p)[0]
    assert g[0,1,0,0]<0 and g[0,1,0,1]>0 and g[0,1,4,4]==0 and g[0,0,0,0]==0
    v = tversky_loss(p,y*0,window=3)
    assert v.item()==0 and not torch.autograd.grad(v,p)[0].any()
