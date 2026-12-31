"""Input geometry, gradient flow and checkpoint round-trip of the four WASB ablations."""
import unittest
import torch
from ball_detect.engine.train_wasb import WasbWrapper, auxiliary_wbce
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.losses import wbce_loss
from ball_detect.models.wasb_checkpoint import from_state


class WasbBranches(unittest.TestCase):
    def test_mnop(self):
        for name, n, branch in [('M',5,''),('N',3,'fusion'),('O',3,'shallow'),('P',3,'')]:
            with self.subTest(variant=name):
                net=HRNet(n,3,residual_input=True,feature_branch=branch,auxiliary_heatmap=name=='P')
                model=WasbWrapper(net)
                optim=torch.optim.AdamW(net.parameters(),lr=1e-4)
                x=torch.randn(2,3*n,32,48)
                y=torch.zeros(2,3,32,48)
                y[0,:,11:16,20:25]=1
                for step in range(2):
                    optim.zero_grad()
                    out=model(x)
                    if name=='P':
                        self.assertEqual(out[1].shape,(2,3,16,24))
                        loss=wbce_loss(out[0],y)+.25*auxiliary_wbce(out[1],y,wbce_loss)
                    else:
                        loss=wbce_loss(out,y)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertGreater(net.conv1.weight.grad[:,-1].abs().sum().item(),0)
                    if step:
                        for key, p in net.named_parameters():
                            if key.startswith(('motion_stem.', 'shallow_skip.', 'aux_head.')):
                                self.assertGreater(p.grad.abs().sum().item(),0,key)
                    optim.step()
                restored=from_state(model.state_dict()).eval()
                with torch.no_grad():
                    pred=model.eval()(x)
                    self.assertEqual(pred.shape,y.shape)
                    torch.testing.assert_close(restored(x)[0].sigmoid(),pred,atol=0,rtol=0)

    def test_aux_border(self):
        y=torch.zeros(1,3,32,48)
        y[0,0,31,47]=1
        aux=torch.full((1,3,16,24),0.3,requires_grad=True)
        auxiliary_wbce(aux,y,wbce_loss).backward()
        self.assertLess(aux.grad[0,0,-1,-1],0)
        self.assertTrue((aux.grad[:,1:] > 0).all())
