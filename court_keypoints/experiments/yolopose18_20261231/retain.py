import os, sys, time, math, json, cv2, random, copy, numpy as np, torch
from pathlib import Path
import torch.nn.functional as F
from ultralytics.cfg import get_cfg
from ultralytics import YOLO
# Match the deployed letterbox transform using this project's own implementation.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))
from court_pose_768x448_infer import preprocess
from concurrent.futures import ThreadPoolExecutor

torch.set_num_threads(3)
cv2.setNumThreads(1)
M = Path(os.environ["M"])
Y = Path(os.environ["Y"])
data = json.loads((Y / "snapshot.json").read_bytes())
assert len(data) == 732 and all(r["net_post_status"] == "reviewed" for r in data)
assert (
    len(
        {r["sha"] for r in data if r["split"] == "train"}
        & {r["sha"] for r in data if r["split"] == "val"}
    )
    == 0
)


def load(row):
    im = cv2.imread(row["file"])
    x, s, (l, t) = preprocess(im)
    xy = [
        [row["points"][k][0] * s + l, row["points"][k][1] * s + t]
        if k in row["points"]
        else [-1, -1]
        for k in map(str,range(1,19))
    ]
    return (np.rint(x[0] * 255).astype("uint8"), xy, 1280 / row["wh"][0] / s)


def cache(split):
    rows = [r for r in data if r["split"] == split]
    with ThreadPoolExecutor(6) as pool:
        packs = list(pool.map(load, rows))
    return tuple(torch.as_tensor(np.stack(k), device="cuda") for k in zip(*packs))


def augment(im, pt):
    b = len(im)

    def rand(*sz):
        return torch.rand(b, *sz, device=im.device) * 2 - 1

    a = rand() * 0.085
    cs = a.cos()
    sn = a.sin()
    sx = 1 + rand() * 0.14
    sy = sx * (1 + rand() * 0.045)
    flip = rand() < 0
    sx = torch.where(flip, -sx, sx)
    mat = torch.stack([sx * cs, -sy * sn, sx * sn, sy * cs], 1).view(b, 2, 2)
    v = torch.tensor([384.0, 224.0], device=im.device)
    trans = rand(2) * v * 0.11
    inv = torch.stack([cs / sx, sn / sx, -sn / sy, cs / sy], 1).view(b, 2, 2)
    shift = -torch.bmm(inv, trans[:, :, None])
    theta = torch.cat((inv * v, shift), 2) / v[None, :, None]
    grid = F.affine_grid(theta, im.shape, align_corners=False)
    img = F.grid_sample(im - 0.447, grid, align_corners=False) + 0.447
    img = (
        img * (1 + 0.28 * rand(1, 1, 1) + 0.075 * rand(3, 1, 1)) + 0.055 * rand(1, 1, 1)
    ).clamp(0, 1)
    visible = pt[:, :, 0] >= 0
    xy = (pt - v) @ mat.transpose(1, 2) + v + trans[:, None]
    visible = visible & ((xy >= 0) & (xy < 2 * v)).all(2)
    return (
        img,
        torch.where(flip[:, None, None], xy[:,perm], xy),
        torch.where(flip[:, None], visible[:,perm], visible),
    )


perm=[1,0,3,2,5,4,7,6,9,8,11,10,12,13,14,15,17,16]
@torch.no_grad()
def expand(m,test):
    h=m.model[-1]
    assert h.nc==16 and h.kpt_shape==[1,3] and h.end2end
    torch.backends.cudnn.allow_tf32=False
    before=m.eval()(test)[1]['one2one']
    for branch in (h.cv3,h.one2one_cv3):
        for layer in branch:
            old=layer[-1]
            assert old.kernel_size==(1,1) and old.out_channels==16
            new=torch.nn.Conv2d(old.in_channels,18,1).to(old.weight)
            for x,y in zip(old.parameters(),new.parameters()):
                y[:16].copy_(x)
                y[16:].copy_(x[14:16])
                assert torch.equal(y[:16],x)
            new.bias[16:].sub_(3)
            layer[-1]=new
    m.nc=m.yaml['nc']=h.nc=18
    h.no=h.nc+4*h.reg_max
    m.names={i:f'point_{i+1}' for i in range(18)}
    after=m.eval()(test)[1]['one2one']
    error={k:(before[k]-after[k][:,:before[k].shape[1]]).abs().max().item() for k in ('scores','boxes','kpts')}
    print('expansion max abs diff',error)
    assert max(error.values())<1e-4
    torch.backends.cudnn.allow_tf32=True
    return m

@torch.no_grad()
def evaluate(m,valid):
    im,gt,scale=valid
    out=torch.cat([m(x.float()/255)[0] for x in im.split(8)])
    metrics=[]
    for start,end in ((0,16),(16,18)):
        scores=torch.where(out[:,:,5,None]==torch.arange(start,end,device='cuda'),out[:,:,4,None],-1.)
        val,idx=scores.max(1)
        res=out[torch.arange(len(out))[:,None],idx]
        have=(val>=.25)&(res[:,:,8]>=.5)
        label=gt[:,start:end]
        good=label[:,:,0]>=0
        d=((res[:,:,6:8]-label).norm(dim=2)*scale[:,None])[have&good]
        metrics.extend([round(float(2*(d<=t).sum()/(have.sum()+good.sum())),5) for t in [3,6,10]])
    return metrics

def run(folder,epochs,first,seed):
    torch.cuda.set_per_process_memory_fraction(.40)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    save=Path(folder)
    save.mkdir()
    valid=cache('val')
    m=expand(YOLO(str(M/'models/court_best.pt')).model.float().cuda(),valid[0][:3].float()/255)
    m.args=get_cfg(overrides=dict(epochs=epochs,task='pose',imgsz=768,data=str(Y/'data.yaml')))
    def dump(model,name):
        torch.save(dict(model=copy.deepcopy(model).cpu().float(),train_args=vars(m.args)),save/(name+'.pt'))
    dump(m,'expanded')
    print('initial',evaluate(m,valid))
    images,points,_=cache('train')
    print(images.shape,points.shape,points.dtype)
    points=points.float()
    h=m.model[-1]
    m.requires_grad_(False)
    groups=[]
    def group(layers,lr):
        ps=[p for l in layers for p in l.parameters()]
        if ps:
            for p in ps:p.requires_grad_(True)
            groups.append(dict(params=ps,lr=lr))
    group(m.model[first:-1],.000025)
    group([l for b in (h.cv3,h.one2one_cv3) for l in b for l in l[:-1]],.00015)
    group([l[-1] for b in (h.cv3,h.one2one_cv3) for l in b],.003)
    group([h.cv2,h.one2one_cv2,h.cv4,h.one2one_cv4,h.cv4_kpts,h.one2one_cv4_kpts,h.cv4_sigma,h.one2one_cv4_sigma,h.flow_model],.00008)
    teacher=copy.deepcopy(m).eval().requires_grad_(False)
    m.load_state_dict(YOLO("kd/teacher_start.pt").model.float().state_dict())
    ema=copy.deepcopy(m).eval().requires_grad_(False)
    source,target=zip(*[(p,q) for p,q in zip(m.state_dict().values(),ema.state_dict().values()) if p.is_floating_point()])
    optim=torch.optim.AdamW(groups,fused=True,weight_decay=.0005)
    bs=16
    schedule=torch.optim.lr_scheduler.OneCycleLR(optim,[g['lr'] for g in groups],epochs=epochs,steps_per_epoch=math.ceil(len(images)/bs),pct_start=.12,cycle_momentum=False,final_div_factor=8)
    criterion=m.init_criterion()
    best=-1
    size=points.new_tensor([768,448])
    for e in range(epochs):
        t=time.time()
        m.train()
        for layer in m.model[:first]:layer.eval()
        for layer in m.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
        for ix in torch.randperm(len(images),device='cuda').split(bs):
            x,xy,vis=augment(images[ix].float()/255,points[ix])
            i,j=vis.nonzero(as_tuple=True)
            z=xy[i,j]
            a,b=(z-12).clamp_min(0),torch.minimum(z+12,size)
            batch=dict(img=x,batch_idx=i,cls=j[:,None].float(),bboxes=torch.cat(((a+b)/2/size,(b-a)/size),1),keypoints=torch.cat((z/size,torch.ones_like(z[:,:1])*2),1)[:,None,:])
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=m(x)
                loss,items=criterion(pred,batch)
                with torch.no_grad():
                    old=teacher(x)[1]['one2one']
                branch=pred['one2one']
                probs=old['scores'][:,:16].float().sigmoid()
                w=probs.amax(1).detach()
                # Preserve the high-confidence positions and probability distribution of old IDs.
                error=F.smooth_l1_loss(branch['kpts'][:,:2].float(),old['kpts'][:,:2].float(),beta=.1,reduction='none').sum(1)
                kd=((w*error).sum()+.75*((branch['scores'][:,:16].float().sigmoid()-probs).square()).sum())/w.sum().clamp_min(1)
                # Fully supervise local P3 offsets at the newly reviewed post tops.
                c=xy[:,16:]/8
                grid=torch.arange(-1,2,device=x.device)
                grid=torch.cartesian_prod(grid,grid)
                cells=c.floor().long()[:,:,None]+grid
                offsets=c[:,:,None]-cells-.5
                mask=vis[:,16:,None] & (offsets.abs().amax(-1)<1.25) & (cells>=0).all(-1) & (cells[...,0]<96) & (cells[...,1]<56)
                loc=(cells[...,0]+96*cells[...,1]).clamp(0,96*56-1)
                aux=0.
                for part in pred.values():
                    p=part['kpts'][:,:2].transpose(1,2)[torch.arange(len(x),device=x.device)[:,None,None],loc]
                    dif=F.smooth_l1_loss(p.float(),offsets,beta=.13,reduction='none').sum(-1)
                    aux+=(dif*mask).sum()/mask.sum().clamp_min(1)
                loss=loss.sum()+len(x)*(5.0*kd+.50*aux)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),10,error_if_nonfinite=True)
            optim.step()
            schedule.step()
            torch._foreach_lerp_(target,source,.04)
        criterion.update()
        stats=evaluate(ema,valid)
        score=sum(a*b for a,b in zip(stats,[1,2,1,.5,1,.5]))
        print(e+1,stats,round(score,5),round(time.time()-t,2),round(float(loss.detach()),3))
        if score>best:
            best=score
            dump(ema,'best')
            (save/'best.json').write_text(json.dumps(dict(epoch=e+1,metrics=stats)))
    dump(ema,'last')
if __name__=='__main__':
    run(sys.argv[1],*map(int,sys.argv[2:]))
