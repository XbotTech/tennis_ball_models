from functools import partial
import unittest
import torch
from ball_detect.datasets.wasb import window_displacements
from ball_detect.models.losses import wbce_loss
from ball_detect.models.losses.wasb_distill import three_frame_missed_targets, missed_penalty
from ball_detect.engine.train_wasb import matched_context_wbce, displacement_weights


class Triplet(torch.nn.Module):
    def forward(self, x):
        # Encode both the physical input frame and its output position.
        ids = x[:, ::3, 0, 0]
        scores = .60 + .04 * ids + .01 * torch.arange(3, device=x.device)
        y = x.new_full((len(x), 3, 18, 30), .01)
        y[:, :, 8, 10] = scores
        y[:, :, 8, 25] = .99  # Stronger distractor must not suppress correct candidate.
        return {0: torch.logit(y)}


class FiveFrameAblations(unittest.TestCase):
    def test_unknown_legacy_checkpoint_rejected(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from ball_detect.models.losses.wasb_distill import load_guide
        with TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pt"
            torch.save({"model_ema": {}}, path)
            with self.assertRaisesRegex(ValueError, "historical teacher"):
                load_guide(path, dict(width=640, height=360, halfpixel=True), "cpu", frames=3)

    def test_real_neighbors(self):
        labels = [(1, 2., 4.), (1, 10., 4.), (1, 12., 4.), (0, 0., 0.), (1, 28., 4.)]
        self.assertEqual(window_displacements(labels, range(5), 0).tolist(), [8.,8.,2.,-1.,-1.])
        self.assertEqual(window_displacements(labels, [0,0,1,2,3], -1).tolist(), [-1.,8.,8.,2.,-1.])
        self.assertEqual(window_displacements(labels, [1,2,3,4,4], 1).tolist(), [2.,2.,-1.,-1.,-1.])

    def test_only_positive_pixels_change(self):
        p = torch.full((1,5,4,5), .3,requires_grad=True)
        y = torch.zeros_like(p)
        y[0,:,1,2] = 1
        y[0,-1] = -1
        d = torch.tensor([[8.,9.,7.99,-1.,12.]])
        def gradient(w):
            fn = partial(wbce_loss,positive_weight=w)
            return torch.autograd.grad(matched_context_wbce(p,y,fn),p)[0]
        ref = gradient(1.25)
        for edges in (False,True):
            weight = displacement_weights(d,8.,1.5,edges)
            grad = gradient(weight*1.25)
            expected = ref.clone()
            expected[0,0,1,2] *= 1.5
            if not edges:
                expected[0,1,1,2] *= 1.5
            torch.testing.assert_close(grad,expected)
            self.assertEqual(grad[0,-1].abs().sum(),0)

    def test_teacher_mapping_masks_and_gradients(self):
        x = torch.arange(5.).repeat_interleave(3).view(1,15,1,1).expand(2,15,18,30)
        y = torch.zeros(2,5,18,30)
        y[:,:,8,10] = 1
        y[1,0] = y[1,4] = -1
        y[1,2] = 0
        p = torch.full_like(y,.2)
        p[0,3,8,10]=.6
        p.requires_grad_()
        prob,keep = three_frame_missed_targets(Triplet(),x,y,p)
        torch.testing.assert_close(prob[0,:,8,10],torch.tensor([.60,.65,.69,.73,.78]))
        torch.testing.assert_close(prob[1,1:4,8,10],torch.tensor([.64,.69,.74]))
        self.assertEqual(keep.tolist(),[[True,True,True,False,True],[False,True,False,True,False]])
        missed_penalty(p,prob,y,keep).backward()
        self.assertTrue((p.grad[keep].sum((1,2))<0).all())
        self.assertTrue((p.grad[~keep]==0).all())
        self.assertFalse(prob.requires_grad)

    def test_reject_bleeding_component(self):
        class Bleed(Triplet):
            def forward(self,x):
                out = super().forward(x)
                out[0][:,:,8,10:16] = 5.
                return out
        x=torch.zeros(1,15,18,30)
        y=torch.zeros(1,5,18,30)
        y[:,:,8,10]=1
        _,keep=three_frame_missed_targets(Bleed(),x,y,torch.zeros_like(y))
        self.assertFalse(keep.any())
