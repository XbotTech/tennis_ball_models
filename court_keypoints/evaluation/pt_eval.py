from evaluate import *
import torch,time
from ultralytics import YOLO
torch.set_num_threads(4)
def inputs():
 return np.stack([det.preprocess(cv2.imread(a['file']))[0][0]for a in val])
@torch.no_grad()
def pt(path,x,dev):
 model=YOLO(str(path),task='pose').model.to(dev).eval().float()
 model.fuse(verbose=False)
 def forward(b):
  y=model(b)
  if isinstance(y,tuple):y=y[0]
  assert y.shape[1:]==(300,9),y.shape
  return y
 out=torch.cat([forward(z)for z in x.split(4)])
 return out.cpu().numpy()
if __name__=='__main__':
 dev=os.getenv('DEVICE','cpu')
 if dev=='cuda':torch.cuda.set_per_process_memory_fraction(.15)
 x=torch.from_numpy(inputs()).to(dev)
 for tag in sys.argv[1:]:
  start=time.time()
  path=Path('jobs/clean/weights')/(tag+'.pt')
  print('start',path,flush=True)
  y=pt(path,x,dev)
  np.save(tag+'.npy',y)
  report(tag,[unpack(a,q)for a,q in zip(val,y)])
  print('done',tag,time.time()-start,flush=True)
