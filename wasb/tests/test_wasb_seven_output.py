import unittest
from functools import partial

import torch

from ball_detect.datasets.tracknet import input_indices
from ball_detect.engine.train_wasb import _expand_frame_weights, matched_context_wbce
from ball_detect.evaluation.heatmap_eval import metric_outputs
from ball_detect.models.losses import wbce_loss
from ball_detect.models.wasb_checkpoint import from_state
from ball_detect.models.backbones.hrnet import HRNet


class SevenInputs(unittest.TestCase):
    def test_outside_gaps(self):
        clip = dict(frames=['0000.png','0002.png','0003.png','0004.png','0005.png','0006.png','0007.png'],
                    usable=[1,1,1,1,1,0,1])
        self.assertEqual(input_indices(clip, 2, 3, 2), [1,1,2,3,4,4,4])
        clip['usable'][5] = 1
        self.assertEqual(input_indices(clip, 2, 3, 2), [1,1,2,3,4,5,6])
        self.assertEqual(input_indices(clip, 4, 3, 2), [2,3,4,5,6,6,6])

    def test_checkpoint_alignment(self):
        for n in (5, 7):
            state = HRNet(3, 3).state_dict()
            original = state['final_layers.0.weight'].clone()
            expanded = _expand_frame_weights(state, 7, n)
            h = n // 2
            torch.testing.assert_close(expanded['final_layers.0.weight'], original[[0]*h+[1]+[2]*h])
            model = from_state(HRNet(7,n,residual_input=True).state_dict()).eval()
            self.assertEqual(model(torch.zeros(1,21,32,48))[0].shape, (1,n,32,48))

    def test_masked_targets_and_center(self):
        base = partial(wbce_loss,positive_weight=1.25)
        for n in (5, 7):
            h = n // 2
            pred = torch.rand(2,n,4,4,requires_grad=True)
            target = torch.zeros_like(pred)
            target[0,:h-1] = -1
            target[1,h+2:] = -1
            target[0,h,2,2] = 1
            val = matched_context_wbce(pred, target, base)
            val.backward()
            valid = target[:,:,0,0] >= 0
            torch.testing.assert_close(val, base(pred[valid],target[valid]))
            self.assertEqual(pred.grad[~valid].abs().sum(), 0)
            self.assertTrue((pred.grad[valid].abs().sum((1,2)) > 0).all())
            truth = target[:,h-1:h+2]
            torch.testing.assert_close(matched_context_wbce(pred, truth, base),base(pred[:,h-1:h+2],truth))
            torch.testing.assert_close(metric_outputs(pred,3),pred[:,h-1:h+2])
