import numpy as np
mirror_ids=[0,2,1,4,3,6,5,8,7,10,9,12,11,13,14,16,15]
def merge(left,right):
 # Input dictionaries contain id -> [x,y,confidence] with x,y in width-1280 coordinates.
 left,right=({k:[x,y,c or 0.]for k,(x,y,c) in points.items()} for points in (left,right))
 right={mirror_ids[k]:[1280-v[0],v[1],v[2]]for k,v in right.items()}
 out={}
 for k in sorted(set(left)|set(right)):
  l,r=left.get(k),right.get(k)
  if l and r:
   if np.linalg.norm(np.subtract(l[:2],r[:2]))<=9:
    out[k]=[(l[0]+r[0])/2,(l[1]+r[1])/2,max(l[2],r[2])]
   else:out[k]=max([l,r],key=lambda v:v[2])
  elif (l or r)[2]>.27:out[k]=l or r
 filtered={}
 for k,v in sorted(out.items(),key=lambda kv:-kv[1][2]):
  if all(np.linalg.norm(np.subtract(v[:2],p[:2]))>4 for p in filtered.values()):filtered[k]=v
 return filtered
def predict_mirror(image,session,det):
 # det is models.court_pose_768x448_infer. Return original-pixel landmarks.
 x,scale,pad=det.preprocess(image);h,w=image.shape[:2]
 def get(z):
  y=session.run(None,{session.get_inputs()[0].name:np.ascontiguousarray(z)})[0][0]
  points=det.decode_points(y,(h,w),scale,pad,0)
  obj=det.assemble_court(points,.5,.25,(h,w))
  return {p['id']:[p['x']*1280/w,p['y']*1280/w,p['detection_confidence']] for p in obj[0]['keypoints']} if obj else {}
 return {k:[v[0]*w/1280,v[1]*w/1280,v[2]]for k,v in merge(get(x),get(x[:,:,:,::-1])).items()}
if __name__=='__main__':
 from evaluate import *
 for tag in sys.argv[1:]:
  left,right=[np.load(tag+post+'.npy')for post in ('','_flip')]
  ps=[merge(unpack(a,l),unpack(a,r)) for a,l,r in zip(val,left,right)]
  report(tag+'_mirror',ps)
