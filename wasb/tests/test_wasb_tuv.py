"""Checks for five-frame loss weighting and ordered feature fusion."""
import unittest
from functools import partial
import torch
from ball_detect.engine.train_wasb import matched_context_wbce
from ball_detect.models.backbones.hrnet import HRNet, TemporalDifferenceStem
from ball_detect.models.losses import wbce_loss
from ball_detect.models.wasb_checkpoint import from_state


class FiveFrameAblation(unittest.TestCase):
    def test_masked_weighted_mean(self):
        pred = torch.linspace(.05, .95, 120).reshape(2, 5, 3, 4).requires_grad_()
        target = torch.zeros_like(pred)
        target[0, 0] = -1
        target[1, -1] = -1
        target[0, 2, 1, 2] = 1
        valid = target[:, :, 0, 0] >= 0
        base = partial(wbce_loss, positive_weight=1.25)
        weights = torch.tensor([1., 1., 2., 1., 1.])
        val = matched_context_wbce(pred, target, base, weights)
        expected = base(torch.cat((pred[valid], pred[:, 2])),
                        torch.cat((target[valid], target[:, 2])))
        torch.testing.assert_close(val, expected)
        torch.testing.assert_close(val, matched_context_wbce(pred, target, base, weights * 3.))
        val.backward()
        self.assertEqual(pred.grad[~valid].abs().sum(), 0)
        self.assertTrue((pred.grad[valid].abs().sum((1, 2)) > 0).all())
        torch.testing.assert_close(matched_context_wbce(pred, target[:, 1:4], base, weights),
                                   base(pred[:, 1:4], target[:, 1:4]))
        torch.testing.assert_close(matched_context_wbce(pred, target, base, weights * 0 + 1),
                                   matched_context_wbce(pred, target, base))

    def test_center_gradient(self):
        pred = torch.full((1, 5, 4, 4), .2, requires_grad=True)
        matched_context_wbce(pred, torch.zeros_like(pred), wbce_loss,
                             torch.tensor([1., 1., 2., 1., 1.])).backward()
        torch.testing.assert_close(pred.grad[:, 2], 2 * pred.grad[:, 0])

    @torch.no_grad()
    def test_signed_order_and_batch_separation(self):
        stem = TemporalDifferenceStem(64, 1).eval()
        inputs = torch.randn(2, 5, 3, 18, 24)
        seen = []
        stem.mix.register_forward_pre_hook(lambda _, x: seen.append(x[0]))
        for seq in (inputs, inputs.flip(1), inputs[:, :1].expand_as(inputs)):
            stem(seq.flatten(1, 2).contiguous(memory_format=torch.channels_last))
        expected = torch.stack([stem.encode(inputs[:, i]) for i in range(5)], dim=1)
        torch.testing.assert_close(seen[0], expected.diff(dim=1).flatten(1, 2))
        torch.testing.assert_close(seen[1].unflatten(1, (4, 8)), -seen[0].unflatten(1, (4, 8)).flip(1))
        torch.testing.assert_close(seen[2], torch.zeros_like(seen[2]))

    @torch.no_grad()
    def test_zero_projection_and_strict_reload(self):
        base = HRNet(5, 5, residual_input=True).eval()
        net = HRNet(5, 5, residual_input=True, feature_branch="temporal").eval()
        net.load_state_dict({**net.state_dict(), **base.state_dict()})
        x = torch.randn(2, 15, 32, 48)
        torch.testing.assert_close(net(x)[0], base(x)[0], rtol=0, atol=0)
        net.temporal_stem.mix[-1].weight.normal_(0, .02)
        self.assertFalse(torch.equal(net(x)[0], base(x)[0]))
        state = {"module.hrnet." + k:v for k,v in net.state_dict().items()}
        clone = from_state(state).eval()
        torch.testing.assert_close(net(x)[0], clone(x)[0])
        state.pop("module.hrnet.temporal_stem.mix.3.weight")
        with self.assertRaises(RuntimeError):
            from_state(state)
