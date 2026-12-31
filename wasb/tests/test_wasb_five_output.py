import unittest
import torch
from functools import partial
from ball_detect.engine.train_wasb import _expand_frame_weights, matched_five_wbce
from ball_detect.evaluation.heatmap_eval import metric_outputs
from ball_detect.models.losses import wbce_loss
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.wasb_checkpoint import from_state
from ball_detect.datasets.tracknet import input_indices


class FiveOutputs(unittest.TestCase):
    def test_alignment(self):
        x=torch.arange(5).view(1,5,1,1)
        self.assertEqual(metric_outputs(x,3).flatten().tolist(),[1,2,3])
        self.assertEqual(metric_outputs(x,5).flatten().tolist(),list(range(5)))
        self.assertEqual(metric_outputs(x.numpy(),3)[0,1,0,0],2)
        with self.assertRaises(ValueError):
            metric_outputs(x,4)

    def test_wbce(self):
        x=torch.linspace(.1,.9,120).reshape(2,5,3,4).requires_grad_()
        y=torch.zeros_like(x)
        y[0,0]=-1; y[1,-1]=-1; y[1,0,0,0]=1
        base=partial(wbce_loss,positive_weight=1.25)
        v=matched_five_wbce(x,y,base)
        valid=y[:,:,0,0]>=0
        torch.testing.assert_close(v,base(x[valid],y[valid]))
        v.backward()
        self.assertEqual(x.grad[~valid].abs().sum(),0)
        self.assertTrue((x.grad[valid].abs().sum((1,2))>0).all())
        torch.testing.assert_close(matched_five_wbce(x,y[:,1:4],base),base(x[:,1:4],y[:,1:4]))

    def test_head(self):
        sd=HRNet(3,3).state_dict()
        w=sd['final_layers.0.weight']
        expanded=_expand_frame_weights(sd,5,5)
        torch.testing.assert_close(expanded['final_layers.0.weight'],w[[0,0,1,2,2]])
        m=HRNet(5,5,residual_input=True)
        restored=from_state(m.state_dict()).eval()
        self.assertEqual(restored(torch.zeros(1,15,32,48))[0].shape,(1,5,32,48))

    def test_gap_masks(self):
        c={'frames':['0000.png','0002.png','0003.png','0004.png','0005.png'], 'usable':[1,1,1,1,0]}
        self.assertEqual(input_indices(c,1,3,1),[1,1,2,3,3])
