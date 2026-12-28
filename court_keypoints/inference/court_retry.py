"""Optional calibration fallback. Input point values are [x,y,confidence] in 1280-wide coordinates.
Call repair(points) after the project's usual keypoint decoding. No manual points needed.
"""
from itertools import combinations
import numpy as np,cv2
if __name__=="__main__":import evaluate
from court_geometry import COURT_POINTS,_fit_homography,transform_points
def residual(p):
 try:
  h,ids,errors=_fit_homography({k:v[:2]for k,v in p.items()if k<=14})
  result=np.array(list(errors.values()))
  corners=transform_points(COURT_POINTS[:4],h)
  if corners[1,0]<=corners[0,0] or corners[3,0]<=corners[2,0]:return None
  return np.median(result),np.max(result),h
 except (ValueError,cv2.error,np.linalg.LinAlgError):return None
def repair(p):
 base=residual(p)
 if base is not None and base[0]<=24:return p
 ids=[k for k in p if k<=14]
 if len(ids)>=7:
  h,mask=cv2.findHomography(COURT_POINTS[np.array(ids)-1],np.array([p[k][:2]for k in ids]),cv2.RANSAC,8)
  if h is not None and mask.sum()>=max(6,len(ids)*.65):
   projected=transform_points(COURT_POINTS,h)
   q={k:v for k,v in p.items()if k>14 or np.linalg.norm(projected[k-1]-v[:2])<24}
   fit=residual(q)
   if fit is not None and fit[0]<6 and fit[1]<20:return q
 # If a baseline has crossed IDs, enumerate ordered correspondences on that baseline.
 confident={k:v for k,v in p.items()if (v[2]or 0)>.45}
 choices=[]
 for row in [(3,7,8,4),(1,5,6,2)]:
  present=[k for k in row if k in confident]
  aligned=sorted(present,key=lambda k:confident[k][0])
  if len(present)<2 or aligned==present:continue
  other={k:v for k,v in confident.items()if k not in row}
  for pos in combinations(row,len(present)):
   q=other.copy()
   q.update({j:confident[k]for k,j in zip(aligned,pos)})
   if sum(k<=14 for k in q)<5:continue
   fit=residual(q)
   if fit is None or fit[0]>6 or fit[1]>12:continue
   choices.append((fit[0]+.25*fit[1]+sum(i!=j for i,j in zip(aligned,pos)),q))
 return min(choices,key=lambda item:item[0])[1] if choices else p
if __name__=='__main__':
 from evaluate import *
 for name in sys.argv[1:]:
  pp=[];changes=[]
  for a,p in zip(val,json.load(open(name+'.json'))['pred']):
   p={int(k):v for k,v in p.items()};q=repair(p)
   if p!=q:changes.append(a['title'])
   pp.append(q)
  print(name,changes)
  report(name+'_retry',pp)
