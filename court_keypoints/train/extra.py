from sample import *
from collections import defaultdict
if __name__=='__main__':
 groups=defaultdict(list)
 for a in rows:
  if a['split']=='train' and a['title'].startswith(('feishu_','full_match_video_')):groups[a['title'].split('_frames_')[0]].append(a)
 def process(item):
  name,items=item
  path=D/'videos'/('20261023/飞书20261023-'+name.split('_')[-1]+'.mp4' if name.startswith('feishu') else name+'.mp4')
  cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);assert cap.isOpened()
  n=int(cap.get(7));ids=choose(n,name)
  seqs=defaultdict(list)
  for idx in ids:
   a=min(items,key=lambda a:abs(int(a['title'].split('_frames_')[1].split('.')[0])-idx))
   seqs[a['n']].append(idx)
  for i,ix in seqs.items():
   a=rows[i];ref=prepare(a);dest=Path('temporal')/str(i);dest.mkdir(exist_ok=True,parents=True);rec=[]
   for idx in ix:
    cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,im=cap.read()
    if not ok or abs(im.shape[1]/im.shape[0]-a['wh'][0]/a['wh'][1])>.005:continue
    im=resize(im)[0];result=align(ref,im)
    if result is None:continue
    pts,check=result
    p={k:[round(x,3),round(y,3)]for k,(x,y)in zip(a['points'],pts)if 0<=x<768 and 0<=y<448}
    if len(p)<4:continue
    assert cv2.imwrite(str(dest/f'{idx}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,94])
    rec.append(dict(frame=idx,points=p,check=check))
   (dest/'frames.json').write_text(json.dumps(dict(id=a['id'],n=n,sampled=ix,records=rec)))
   print(i,name,n,len(ix),len(rec))
  cap.release()
 with ThreadPoolExecutor(3)as pool:list(pool.map(process,groups.items()))
