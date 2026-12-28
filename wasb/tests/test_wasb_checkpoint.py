import unittest
import torch
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.wasb_checkpoint import from_state


class CheckpointTests(unittest.TestCase):
    def test_model_variants(self):
        for n, residual, split in [(3,False,False),(3,True,False),(3,True,True),(5,False,False)]:
            with self.subTest(frames=n, residual=residual, split=split):
                original = HRNet(n, 3, residual_input=residual, split_residual=split).eval()
                with torch.no_grad():
                    original.conv1.weight.normal_(std=.02)
                    sd = {'hrnet.' + k: v for k,v in original.state_dict().items()}
                    imported = from_state(sd, frames_out=3).eval()
                    x = torch.randn(1, n * 3, 64, 96)
                    torch.testing.assert_close(imported(x)[0], original(x)[0], rtol=0, atol=0)

    def test_reject_wrong_shape(self):
        with self.assertRaises(ValueError):
            from_state(HRNet(5,3).state_dict(), frames_in=3)
