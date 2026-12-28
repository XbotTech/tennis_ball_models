"""CPU regressions for three supervised frames with optional context and peak terms."""
import unittest
from types import SimpleNamespace

import torch
from ball_detect.datasets.tracknet import input_indices
from ball_detect.evaluation.heatmap_eval import CachedEvalDataset
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.losses.peak import PeakLoss


class TemporalTests(unittest.TestCase):
    def test_context_respects_gaps_masks_and_boundaries(self):
        clip = dict(frames=['0.png', '1.png', '2.png', '3.png', '5.png'], usable=[True]*5)
        self.assertEqual(input_indices(clip, 1, 3, 1), [0, 1, 2, 3, 3])
        clip['usable'][0] = False
        self.assertEqual(input_indices(clip, 1, 3, 1), [1, 1, 2, 3, 3])
        self.assertEqual(input_indices(clip, 0, 3, 1), [0, 0, 1, 2, 3])
        self.assertEqual(list(input_indices(clip, 1, 3, 0)), [1, 2, 3])

    def test_imagenet_five_inputs_three_targets(self):
        frame = torch.rand(15, 2, 2)
        ds = SimpleNamespace(seq_len=3, start=-1, _samples=[(0, 2)],
                             _clips=[dict(labels=[(1, float(i), 0.) for i in range(5)])],
                             get_eval_sample=lambda i, cache=None: (frame, 1, (2., 0.)))
        x, _, _, cx, _, valid = CachedEvalDataset(ds, normalize='imagenet')[0]
        expected = ((frame.view(5, 3, 2, 2) - torch.tensor([.485, .456, .406])[:, None, None])
                    / torch.tensor([.229, .224, .225])[:, None, None])
        torch.testing.assert_close(x, expected.flatten(0, 1))
        self.assertEqual(cx.tolist(), [1., 2., 3.])
        self.assertEqual(valid.tolist(), [True]*3)

    def test_split_difference_preserves_order(self):
        rgb = torch.rand(1, 3, 3, 4, 4)
        net = HRNet(3, 3, residual_input=True, split_residual=True)
        f = net._prepare_input(rgb.flatten(1, 2))
        r = net._prepare_input(rgb.flip(1).flatten(1, 2))
        self.assertEqual(f.shape[1], 11)
        torch.testing.assert_close(r[:, 9:], f[:, 9:].flip(1))
        avg = HRNet(3, 3, residual_input=True)._prepare_input(rgb.flatten(1, 2))
        torch.testing.assert_close(avg[:, 9], f[:, 9:].mean(1))

    def test_negative_only_topk(self):
        p = torch.linspace(.1, .99, 32).view(1, 2, 4, 4).requires_grad_()
        y = torch.zeros_like(p)
        y[:, 1, 0, 0] = 1
        loss = PeakLoss('empty_background', 8, 1.)(p, y)
        grad = torch.autograd.grad(loss, p)[0]
        self.assertEqual((grad[:, 0] > 0).sum().item(), 8)
        self.assertEqual(grad[:, 1].abs().max().item(), 0.)

    def test_weak_target_only_inside_disk(self):
        p = torch.full((1, 3, 4, 4), .3)
        y = torch.zeros_like(p)
        y[0, 1:, 1:3, 1:3] = 1.
        p[0, 2] = .8
        p.requires_grad_()
        loss = PeakLoss('weak_target', 4, 8.)(p, y)
        grad = torch.autograd.grad(loss, p)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual((grad < 0).sum().item(), 4)
        self.assertEqual(grad[y == 0].abs().max().item(), 0.)
        self.assertEqual(grad[:, 2].abs().max().item(), 0.)


if __name__ == '__main__':
    unittest.main()
