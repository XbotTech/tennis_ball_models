import unittest
import torch
from ball_detect.models.losses.wasb_distill import penalty, quality, split_peer, targets
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.wasb_checkpoint import from_state


class Fixed(torch.nn.Module):
    def __init__(self, maps):
        super().__init__()
        self.maps = maps

    def forward(self, x):
        return {0: torch.logit(self.maps)}


class TestDistillation(unittest.TestCase):
    def test_guided_localization_negative_and_padding(self):
        y = torch.zeros(1, 5, 8, 8)
        y[0, :3, 2, 3] = 1
        y[0, 4] = -1
        a = torch.full_like(y, .02)
        b = torch.full_like(y, .03)
        a[0, :2, 2, 3] = .95
        a[0, 3, 0, 0] = .6
        b[0, 0, 2, 3] = .7
        b[0, 0, 1, 1] = .9
        b[0, 1, 2, 3] = .8
        guides = [Fixed(a), Fixed(b)]
        soft, mask = targets(guides, None, y, True)
        self.assertEqual(mask.tolist(), [[True, True, False, True, False]])
        torch.testing.assert_close(soft[0, 0], a[0, 0])
        torch.testing.assert_close(soft[0, 3], b[0, 3])
        torch.testing.assert_close(soft[0, 1],
            (.95**4*a[0, 1]+.8**4*b[0, 1])/(.95**4+.8**4))
        fused, mask_baseline = targets(guides, None, y, False)
        self.assertEqual(mask_baseline.tolist(), [[True, True, True, True, False]])
        torch.testing.assert_close(fused[:, :4], ((a+b)/2)[:, :4])
        pred = torch.full_like(y, .4, requires_grad=True)
        penalty(pred, soft, y, mask).backward()
        self.assertTrue((pred.grad[~mask] == 0).all())
        self.assertTrue((pred.grad[mask].abs().sum((1, 2)) > 0).all())

    def test_no_teacher_fallback(self):
        gt = torch.ones(2, 5, 4, 5)
        soft, mask = targets([Fixed(gt*.2)], None, gt, True)
        z = torch.full_like(gt, .7, requires_grad=True)
        loss = penalty(z, soft, gt, mask)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertTrue((z.grad == 0).all())

    def test_mutual_target_detached(self):
        truth = torch.zeros(2, 5, 4, 4)
        a = torch.full_like(truth, .2, requires_grad=True)
        b = torch.full_like(truth, .3, requires_grad=True)
        penalty(a,b,truth,quality(b,truth)>0).backward()
        self.assertIsNone(b.grad)
        self.assertGreater(a.grad.abs().sum(), 0)
        penalty(b,a,truth,quality(a,truth)>0).backward()
        self.assertGreater(b.grad.abs().sum(), 0)

    def test_student_only_and_roundtrip(self):
        model = HRNet(5,5,residual_input=True,feature_branch='temporal_multi').eval()
        state = {'hrnet.'+k:v for k,v in model.state_dict().items()}
        state['peer.conv1.weight'] = torch.zeros(1)
        peer = split_peer(state)
        self.assertEqual(list(peer), ['peer.conv1.weight'])
        self.assertNotIn('peer.conv1.weight',state)
        clone = from_state(state).eval()
        x = torch.randn(1,15,48,64)
        torch.testing.assert_close(model(x)[0],clone(x)[0])
