from pathlib import Path
import ctypes
ctypes.CDLL(None).prctl(41,1,0,0,0)
import json,sys,os,cv2,numpy as np
import onnxruntime as ort
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parent/'inference')]
from paths import MODELS,TENNIS_BALL
import court_pose_768x448_infer as det
from court_geometry import COURT_POINTS,transform_points,_fit_homography
cv2.setNumThreads(1)
rows=json.load(open('snapshot.json'))
val=[a for a in rows if a['split']!='train']
def truth(a):
 return {int(k):np.array(v)*1280/a['wh'][0] for k,v in a['points'].items()}
def predict(model):
 opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
 ss=ort.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
 out=[]
 for a in val:
  im=cv2.imread(a['file']);x,scale,pad=det.preprocess(im)
  y=ss.run(None,{ss.get_inputs()[0].name:x})[0]
  assert y.shape==(1,300,9),y.shape
  out.append(y[0])
 return np.stack(out)
def unpack(a,y,conf=.25):
 w,h=a['wh'];scale=min(768/w,448/h);pad=[(768-round(w*scale))//2,(448-round(h*scale))//2]
 pts=det.decode_points(y,(h,w),scale,pad,0)
 obj=det.assemble_court(pts,.5,conf,(h,w))
 return {p['id']:[p['x']*1280/w,p['y']*1280/w,p['detection_confidence']] for p in obj[0]['keypoints']} if obj else {}
def fit(pred,robust=False):
 p={k:np.array(v[:2])for k,v in pred.items() if k<=14}
 if len(p)<4:return None
 try:
  if robust and len(p)>=6:
   H,mask=cv2.findHomography(COURT_POINTS[np.array(list(p))-1],np.array(list(p.values())),cv2.RANSAC,8)
   if mask is None or mask.sum()<5:return None
   p={i:v for (i,v),flag in zip(p.items(),mask.ravel())if flag}
  return _fit_homography(p)[0]
 except (ValueError,cv2.error,np.linalg.LinAlgError):return None
def projecterr(pred,gt,robust):
 H=fit(pred,robust)
 if H is None:return None
 try:
  pp=transform_points(COURT_POINTS,H)
  e=[np.linalg.norm(pp[k-1]-x)for k,x in gt.items()if k<=14]
  return float(np.median(e))
 except ValueError:return None
def score(a,pred):
 gt=truth(a);e={k:float(np.linalg.norm(gt[k]-v[:2]))for k,v in pred.items() if k in gt}
 return dict(name=a['title'],idx=a['idx'],id=a['id'],kind=a['kind'],changed=a['changed'],n=len(gt),det=len(pred),err=e,miss=sorted(gt.keys()-pred.keys()),extra=sorted(pred.keys()-gt.keys()),ls=projecterr(pred,gt,False),robust=projecterr(pred,gt,True))
def summary(sub):
 gt=sum(x['n']for x in sub);p=sum(x['det']for x in sub);e=np.array([v for x in sub for v in x['err'].values()])
 ans=dict(images=len(sub),gt=gt,pred=p,missing=gt-len(e),extra=p-len(e),gross=int((e>20).sum()),median=float(np.median(e)) if len(e) else None,p90=float(np.percentile(e,90))if len(e)else None)
 for t in [3,6,10,20]:
  tp=int((e<=t).sum())
  ans['at'+str(t)]=dict(tp=tp,precision=tp/max(p,1),recall=tp/gt,f1=2*tp/(gt+p))
 for key in ('ls','robust'):ans[key+'10']=sum(x[key]!=None and x[key]<=10 for x in sub)
 return ans
def details(records):
 return {k:summary([x for x in records if test(x)])for k,test in dict(all54=lambda x:x['kind']!='aux',tsm=lambda x:x['kind']=='tsm',full=lambda x:x['kind']=='full',new38=lambda x:bool(x['idx']),edited15=lambda x:x['changed'],monitor=lambda x:x['kind']=='aux',full12=lambda x:x['kind']=='full' and x['idx']!=126).items()}
def report(name,ps):
 rec=[score(a,p) for a,p in zip(val,ps)]
 s=details(rec)
 json.dump(dict(scores=s,records=rec,pred=ps),open(name+'.json','w'),indent=2,ensure_ascii=False,allow_nan=False)
 for k,m in s.items():print(name,k,m['gt'],m['pred'],m['missing'],m['gross'],*[round(m['at'+str(t)]['f1']*100,2)for t in (3,6,10)],m['ls10'],m['robust10'],flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:
  path=TENNIS_BALL/'models/court_pose_768x448.onnx' if n=='old' else (MODELS/'court_best.onnx' if n=='court_best' else Path(n+'.onnx'))
  raw=predict(path);np.save(n+'.npy',raw)
  report(n,[unpack(a,y)for a,y in zip(val,raw)])

