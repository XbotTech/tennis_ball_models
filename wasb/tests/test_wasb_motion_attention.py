import torch
from ball_detect.models.motion_attention import MotionAttention,hard_background,motion_objective
from ball_detect.models.backbones.hrnet import HRNet
from ball_detect.models.wasb_checkpoint import from_state

def test_attention_and_reload():
    torch.manual_seed(4)
    x=torch.randn(2,15,32,48)
    diffs=torch.rand(2,4,32,48)
    raw=HRNet(5,5,residual_input=True,feature_branch='temporal',motion_attention='raw')
    raw.eval()
    y=torch.cat([x,diffs],1)
    with torch.no_grad():
        torch.testing.assert_close(raw(y)[0],raw(torch.cat([x,1-diffs],1))[0])
        raw.motion_attention.encoder[-1].weight.normal_(0,.2)
        expected=raw(y)[0]
        assert not torch.equal(expected,raw(torch.cat([x,1-diffs],1))[0])
        state=from_state(raw.state_dict()).eval()
        torch.testing.assert_close(expected,state(y)[0])
    state.train()
    for i in range(2):
        x0=torch.cat((x,diffs),1).to(memory_format=torch.channels_last)
        maps,prob=state(x0,with_motion=True)
        truth=torch.zeros_like(prob)
        truth[0,:,10:15,20:25]=1
        truth[0,0]=-1
        valid=truth[:,:,0,0]>=0
        loss=motion_objective(prob,truth,valid)+4*hard_background(maps[0].sigmoid(),truth,valid)
        loss.backward()
        assert torch.isfinite(loss)
        assert state.motion_attention.encoder[0].weight.grad.abs().sum()>0
        state.zero_grad()
def test_min_and_boundaries():
    m=MotionAttention()
    inputs=[]
    m.encoder.register_forward_pre_hook(lambda layer,z:inputs.append(z[0]))
    p=torch.tensor([.8,.1,.5,.3])[None,:,None,None].expand(1,-1,3,3)
    g,q=m(p)
    torch.testing.assert_close(g,torch.ones_like(g))
    torch.testing.assert_close(inputs[0][0,4:,0,0],torch.tensor([.8,.1,.1,.3,.3]))
def test_mining():
    p=torch.zeros(2,5,40,40)
    p[:,0,20,20]=.8
    p[:,1,2,4]=.7
    p[:,3,20,26]=.9
    y=torch.zeros_like(p)
    y[:,0,20,20]=1
    y[:,3,20,20]=1
    y[1,1]=-1
    loss=hard_background(p.requires_grad_(),y,y[:,:,0,0]>=0)
    loss.backward()
    assert torch.nonzero(p.grad).tolist()==[[0,1,2,4]]
