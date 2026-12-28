from fit import *
import json,cv2,random,numpy as np
from torch.utils.data import DataLoader
from sample import rows,read
flip=[0,2,1,4,3,6,5,8,7,10,9,12,11,13,14,16,15]
class Replay:
 def __init__(self,ds,epochs,folder):
  self.ds=ds;self.base=len(ds);self.labels=ds.labels
  self.schedule=[list(range(self.base))for _ in range(epochs)]
  self.pool=[]
  rng=random.Random(20261216)
  counts={}
  for a in rows:
   if a['split']!='train':continue
   path=Path('temporal')/str(a['n'])/'frames.json'
   if not path.exists():
    assert a['title'].startswith('commons_'),a['title']
    continue
   data=read(path);assert data['id']==a['id']
   cand=[]
   for r in data['records']:
    ip=path.parent/(str(r['frame'])+'.jpg')
    assert ip.exists()
    cand.append(self.base+len(self.pool))
    self.pool.append((str(ip),r['points']))
   if not cand:continue
   rng.shuffle(cand)
   per={'full':(100+epochs-1)//epochs,'tsm':3,'aux':1}[a['kind']]
   for e in range(epochs):
    self.schedule[e].extend(cand[j%len(cand)]for j in range(e*per,(e+1)*per))
   counts[a['n']]=dict(id=a['id'],kind=a['kind'],sampled=len(data['sampled']),kept=len(cand),uses=epochs*per,unique=min(len(cand),epochs*per))
  (folder/'sampling.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2))
  (folder/'schedule.json').write_text(json.dumps([[self.pool[i-self.base][0]for i in ep if i>=self.base]for ep in self.schedule]))
  print('Replay',len(self.pool),'anchors',self.base,'per epoch',len(self),flush=True)
 def __len__(self):return len(self.schedule[0])
 def __getitem__(self,idx):
  if idx<self.base:return self.ds[idx]
  ip,points=self.pool[idx-self.base]
  im=cv2.imread(ip)
  pts=np.array(list(points.values()),np.float32)
  ids=np.array(list(map(int,points)))
  if random.random()<.5:
   im=cv2.flip(im,1);pts[:,0]=768-pts[:,0];ids=np.asarray(flip)[ids]
  if random.random()<.25:
   x,y=map(int,random.choice(pts));u=random.randint(4,14);v=random.randint(8,29)
   col=random.randint(18,215)
   cv2.rectangle(im,(x-u,y-v),(x+u,y+4),(col,col,col),-1)
  if random.random()<.15:im=cv2.GaussianBlur(im,(5,5),random.uniform(.5,1.4))
  if random.random()<.2:
   gamma=random.uniform(.6,1.65)
   im=cv2.LUT(im,np.uint8(255*(np.arange(256)/255.)**gamma))
  size=np.array([768,448],np.float32);lo=np.maximum(0,pts-12);hi=np.minimum(size,pts+12)
  boxes=np.hstack([(lo+hi)/2/size,(hi-lo)/size])
  kpts=np.c_[pts/size,np.full(len(pts),2,dtype=np.float32)][:,None]
  label=dict(im_file=ip,img=im,ori_shape=(448,768),resized_shape=(448,768),rect_shape=np.array([448,768]),ratio_pad=(1.,1.),cls=(ids-1).astype('f')[:,None],bboxes=boxes,segments=[],keypoints=kpts,bbox_format='xywh',normalized=True)
  return self.ds.transforms(self.ds.update_labels_info(label))
class Plan:
 def __init__(self,ds):self.ds=ds;self.epoch=0
 def __len__(self):return len(self.ds)
 def __iter__(self):
  ids=self.ds.schedule[self.epoch%len(self.ds.schedule)].copy()
  random.Random(613+self.epoch).shuffle(ids);self.epoch+=1
  return iter(ids)
class Trainer(CourtRectTrainer):
 def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
  if mode!='train':return super().get_dataloader(dataset_path,batch_size,rank,mode)
  ds=self.build_dataset(dataset_path,mode,batch_size)
  data=Replay(ds,self.args.epochs,self.save_dir)
  return DataLoader(data,batch_size=batch_size,sampler=Plan(data),num_workers=5,persistent_workers=True,pin_memory=True,collate_fn=ds.collate_fn)
if __name__=='__main__':
 gpu=sys.argv[1];os.environ['CUDA_VISIBLE_DEVICES']=gpu
 torch.cuda.set_per_process_memory_fraction(.57,0)
 config=dict(task='pose',mode='train',model=str(Path(sys.argv[2]).resolve()),data=str(Path('data.yaml').resolve()),project=str(Path('jobs').resolve()),name=sys.argv[3],epochs=int(sys.argv[4]),patience=5,imgsz=768,rect=True,batch=int(sys.argv[5]),device=gpu,workers=4,seed=812,amp=True,optimizer='AdamW',lr0=.000105,lrf=.08,warmup_bias_lr=.00016,warmup_epochs=.6,cos_lr=True,nbs=24,fliplr=0.,flipud=0.,mosaic=0.,mixup=0.,cutmix=0.,close_mosaic=0,multi_scale=0.,degrees=7.,translate=.095,scale=.28,shear=2.7,perspective=.00024,hsv_s=.6,hsv_v=.47,plots=False,save_period=1,freeze=8,cache=False,verbose=False,deterministic=False)
 Trainer(input_shape=(448,768),overrides=config).train()
