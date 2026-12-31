from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.wasb_rknn import optimize, pack, MOTION_SCALE
from ball_detect.tools.wasb_ptq import checkpoint
from ball_detect.tools.wasb_ptq_input import prepare


class PTQTests(unittest.TestCase):
    def test_directory_never_falls_back_to_center_or_last(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("best_center_r4.pt", "last.pt"):
                (root / name).touch()
            with self.assertRaises(FileNotFoundError):
                checkpoint(root)
            new = root / "best_nonoverlap_r4.pt"
            new.touch()
            self.assertEqual(checkpoint(root), new.resolve())
            self.assertEqual(checkpoint(root / "last.pt").name, "last.pt")

    @torch.no_grad()
    def test_float_rewrite_and_portable_input(self):
        torch.manual_seed(123)
        rng = np.random.default_rng(12)
        for n, residual, feature in [(3,False,""),(3,True,""),(5,True,""),
                                     (5,True,"temporal"),(5,True,"temporal_multi"),(7,True,"")]:
            net = HRNet(n, n, residual_input=residual, feature_branch=feature).eval()
            if residual:
                net.conv1.weight[:, -1].normal_(std=.02)
            if net.temporal_stem is not None:
                net.temporal_stem.mix[-1].weight.normal_(std=.1)
            old = net.conv1.weight.clone()
            source = rng.integers(0,256,(n,32,48,3),dtype=np.uint8)
            manifest = dict(frames_in=n, normalization=dict(mean=[.485,.456,.406],std=[.229,.224,.225]),
                            input_nchw=[1,3*n,32,48], motion_scale=None)
            x = torch.from_numpy(prepare(source,manifest))
            if residual:
                manifest["motion_scale"] = MOTION_SCALE
                manifest["input_nchw"][1] += 1
            ext = pack(x,net)
            np.testing.assert_allclose(prepare(source,manifest),ext.numpy(),atol=1e-6)
            native = prepare(source,manifest,scale=.02,zero_point=-14)
            self.assertEqual(native.shape,(1,32,48,3*n+int(residual)))
            self.assertEqual(native.dtype,np.int8)
            opt = optimize(net)
            torch.testing.assert_close(opt(ext)[0],net(x)[0],rtol=1e-4,atol=1e-4)
            self.assertTrue(torch.equal(net.conv1.weight,old))
