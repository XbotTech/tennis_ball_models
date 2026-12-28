from sample import *
import av
def process(a):
 ref=prepare(a);m=read(cat[a['id']])['video'];n=m['frame_count']
 dest=Path('holdout')/str(a['n']);dest.mkdir(exist_ok=True,parents=True)
 frames=choose(6,a['id'])
 rng=random.Random('no_training'+a['id'])
 records=[];seen=set()
 if not m.get('frame_dir'):
  c=av.open(m['path']);s=c.streams.video[0];s.thread_count=1;s.codec_context.skip_frame='NONKEY'
 for j in frames:
  idx=rng.randrange(j*n//6,(j+1)*n//6)
  if m.get('frame_dir'):im=cv2.imread(str(Path(m['frame_dir'])/m['frame_names'][idx]))
  else:
   c.seek(int(s.duration*idx/n),stream=s);f=next(c.decode(s),None)
   if f is None or f.rotation!=0:continue
   idx=f.pts
   if idx in seen:continue
   seen.add(idx);im=f.to_ndarray(format='bgr24')
  im=resize(im)[0];res=align(ref,im)
  if not res:continue
  pts,q=res;p={k:[float(x),float(y)] for k,(x,y)in zip(a['points'],pts) if 0<=x<768 and 0<=y<448}
  path=dest/f'{idx}.jpg';assert cv2.imwrite(str(path),im,[cv2.IMWRITE_JPEG_QUALITY,95])
  records.append(dict(a,points=p,wh=[768,448],file=str(path),quality=q))
 if not m.get('frame_dir'):c.close()
 return records
if __name__=='__main__':
 with ThreadPoolExecutor(5)as pool:
  items=[r for b in pool.map(process,[a for a in rows if a['split']=='val'])for r in b]
 Path('holdout.json').write_text(json.dumps(items,ensure_ascii=False))
 for k in ('tsm','full'):
  sel=[a for a in items if a['kind']==k];print(k,len(sel),len(set(a['id']for a in sel)))
