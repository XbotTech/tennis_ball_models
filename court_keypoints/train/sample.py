from pathlib import Path
import os,json,random,sys,numpy as np,cv2,time,traceback,ctypes
from concurrent.futures import ThreadPoolExecutor
ctypes.CDLL(None).prctl(41,1,0,0,0)
cv2.setNumThreads(1)
read=lambda p:json.loads(Path(p).read_text())
rows=read('snapshot.json')
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import AUX,DATA,TENNIS_BALL_DATA
D=TENNIS_BALL_DATA;H=D/'ball3d_20261216';T=D/'tsm_dataset_review'
cat={x['video_id']:T/x['manifest']for x in read(H/'catalog.json')}
aux=AUX
use_pts=read(DATA/'sources/full_sampling.json')
def choose(n,vid):
 r=random.Random('temporal-100-'+vid);k=min(100,n)
 return [r.randrange(i*n//k,(i+1)*n//k)for i in range(k)]
def resize(im):
 h,w=im.shape[:2];s=min(768/w,448/h)
 u,v=round(w*s),round(h*s);l,b=(768-u)//2,(448-v)//2
 small=cv2.resize(im,(u,v),interpolation=cv2.INTER_LINEAR)
 return cv2.copyMakeBorder(small,b,448-v-b,l,768-u-l,cv2.BORDER_CONSTANT,value=(114,114,114)),np.array([l,b]),s
def prepare(a):
 ref=cv2.imread(a['file']);ref,offset,scale=resize(ref)
 gray=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)
 src=cv2.goodFeaturesToTrack(gray,240,.009,13,blockSize=5)
 pts=np.array(list(a['points'].values()))*scale+offset
 return gray,src,pts
def align(ref,im):
 gray,src,pts=ref
 q,ok,err=cv2.calcOpticalFlowPyrLK(gray,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),src,None,winSize=(19,19),maxLevel=3)
 keep=(ok.ravel()>0)&(err.ravel()<16)
 if keep.sum()<25:return
 u,v=src[keep,0],q[keep,0]
 mat,m=cv2.estimateAffinePartial2D(u,v,ransacReprojThreshold=1.55)
 if mat is None:return
 ins=m.ravel()>0
 if ins.sum()<max(22,.22*len(src),.57*len(u)):return
 spread=np.ptp(u[ins],axis=0)
 if spread[0]<275 or spread[1]<100:return
 transform=lambda p:p@mat[:,:2].T+mat[:,2]
 residual=float(np.median(np.linalg.norm(transform(u[ins])-v[ins],axis=1)))
 corners=np.array([[0,0],[768,0],[0,448],[768,448]])
 motion=float(np.linalg.norm(transform(corners)-corners,axis=1).max())
 if motion>22 or residual>.8:return
 return (pts if motion<.4 else transform(pts)),[int(ins.sum()),round(motion,3),round(residual,3)]
def execute(a):
 i=a['n'];dest=Path('temporal')/str(i);dest.mkdir(exist_ok=True,parents=True)
 out=dest/'frames.json'
 if out.exists():return
 ref=prepare(a);cap=None
 if a['kind']=='aux':
  folder=aux/a['title'].split('_frames_')[0].removeprefix('racketvision_')/'frames'
  paths=sorted(p for p in folder.iterdir()if p.suffix.lower()in ['.jpg','.png','.jpeg']);n=len(paths)
 else:
  m=read(cat[a['id']])['video'];n=m['frame_count']
  if m.get('frame_dir'):paths=[Path(m['frame_dir'])/k for k in m['frame_names']]
  else:
   cap=cv2.VideoCapture(m['path'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);assert cap.isOpened()
   if 'source_frame_indices' in m:indices=m['source_frame_indices']
   elif int(cap.get(7))!=n:indices=[round(t*cap.get(5))for t in m['frame_pts_seconds']]
   else:indices=range(n)
 ids=choose(n,a['id']);records=[]
 for idx in ids:
  if cap is None:im=cv2.imread(str(paths[idx]))
  else:
   cap.set(cv2.CAP_PROP_POS_FRAMES,indices[idx]);ok,im=cap.read()
  if im is None:continue
  if abs(im.shape[1]/im.shape[0]-a['wh'][0]/a['wh'][1])>.005:continue
  im=resize(im)[0];result=align(ref,im)
  if result is None:continue
  pts,quality=result
  p={k:[round(x,3),round(y,3)]for k,(x,y)in zip(a['points'],pts)if 0<=x<768 and 0<=y<448}
  if len(p)<4:continue
  assert cv2.imwrite(str(dest/f'{idx}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,94])
  records.append(dict(frame=idx,points=p,check=quality))
 if cap is not None:cap.release()
 out.write_text(json.dumps(dict(id=a['id'],n=n,sampled=ids,records=records)))
 print(a['kind'],i,n,len(ids),len(records),a['title'],flush=True)
def safe(a):
 try:execute(a)
 except Exception:print('ERROR',a['n'],traceback.format_exc(),flush=True)
if __name__=='__main__':
 group=sys.argv[1];items=[a for a in rows if a['split']=='train'and a['kind']==group and (group!='full' or not use_pts[a['id']]) and (group!='aux' or a['title'].startswith('racketvision_'))]
 with ThreadPoolExecutor(int(sys.argv[2]))as pool:list(pool.map(execute,items))
 print('done',len(items))
