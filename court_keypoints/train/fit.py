import os,sys,ctypes
from pathlib import Path
ctypes.CDLL(None).prctl(41,1,0,0,0)
os.environ.update(YOLO_OFFLINE='true',NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import MODELS,ULTRALYTICS
sys.path.insert(0,str(ULTRALYTICS))
from train_rect import CourtRectTrainer
import torch
from ultralytics.utils import checks
checks.WEIGHTS_DIR=ULTRALYTICS
if __name__=='__main__':
 gpu=int(sys.argv[1]);name=sys.argv[2];epochs=int(sys.argv[3])
 os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
 torch.cuda.set_per_process_memory_fraction(0.40,0)
 weights=MODELS/'yolo26m-pose.pt'
 if len(sys.argv)>4:weights=Path(sys.argv[4]).resolve()
 config=dict(task='pose',mode='train',model=str(weights),data=str(Path('data.yaml').resolve()),project=str(Path('jobs').resolve()),name=name,epochs=epochs,patience=epochs,imgsz=768,rect=True,batch=12,device=str(gpu),workers=3,seed=426,amp=True,optimizer='AdamW',lr0=.00055 if len(sys.argv)==4 else .00013,lrf=.08,warmup_bias_lr=.0008,warmup_epochs=1,cos_lr=True,nbs=24,fliplr=0.,flipud=0.,mosaic=0.,mixup=0.,cutmix=0.,close_mosaic=0,multi_scale=0.,degrees=4.,translate=.055,scale=.18,shear=1.2,perspective=.00012,hsv_s=.45,hsv_v=.35,plots=False,save_period=10,cache=False,verbose=False,deterministic=False)
 trainer=CourtRectTrainer(input_shape=(448,768),overrides=config)
 trainer.train()
