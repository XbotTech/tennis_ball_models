import os,json,sys,cv2,torch,numpy as np,collections
from pathlib import Path
from pose18 import session,det
cv2.setNumThreads(1)
torch.set_num_threads(1)
def inspect(job):
    folder=Path(job)/'best'
    recs=json.loads((folder/'points.json').read_bytes())
    model=session(folder.with_suffix('.onnx'))
    misses=[]
    for r in recs:
        if r['split']!='val':continue
        ids=[k for k in ('17','18') if k in r['gt'] and k not in r['pose']]
        if not ids:continue
        im=cv2.imread(r['file'])
        x,s,pad=det.preprocess(im)
        y=model.run(None,{'images':x})[0][0]
        for k in ids:
            a=y[y[:,5]==int(k)-1]
            d=np.linalg.norm((a[:,6:8]-pad)/s-r['gt'][k],axis=1)*1280/im.shape[1]
            near=a[d<=6]
            score=float(near[:,4].max()) if len(near) else None
            z=dict(n=r['n'],k=k,top=float(a[:,4].max()) if len(a) else None,top_error=float(d[np.argmax(a[:,4])]) if len(a) else None,near_score=score,best_error=float(d.min()) if len(a) else None)
            misses.append(z)
            print(job,r['n'],k,*[round(v,4) if v is not None else '-' for v in list(z.values())[2:]])
    (folder/'miss.json').write_text(json.dumps(misses,indent=2))
    print(job,'misses',len(misses),'any within 6px at min score',[(t,sum((r['near_score'] or 0)>t for r in misses)) for t in [.25,.15,.1,.05,.01,0]])
for job in sys.argv[1:]:inspect(job)
sys.stdout.flush()
os._exit(0)
