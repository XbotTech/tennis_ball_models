from sample import *
import av
def extract(a):
 i=a['n'];dest=Path('temporal')/str(i);dest.mkdir(exist_ok=True,parents=True)
 out=dest/'frames.json'
 if out.exists():return
 ref=prepare(a);m=read(cat[a['id']])['video'];c=av.open(m['path']);s=c.streams.video[0];s.thread_count=1;s.codec_context.skip_frame='NONKEY'
 assert s.width==a['wh'][0] and s.height==a['wh'][1]
 times=choose(s.duration,a['id']);r=random.Random(a['id']);seen=set();records=[]
 for tm in times+[r.randrange(s.duration)for _ in range(70)]:
  c.seek(tm,stream=s);frame=next(c.decode(s),None)
  if frame is None or frame.pts in seen:continue
  idx=frame.pts;seen.add(idx)
  assert frame.rotation==0
  im=resize(frame.to_ndarray(format='bgr24'))[0];result=align(ref,im)
  if result is not None:
   pts,quality=result
   p={k:[round(x,3),round(y,3)]for k,(x,y)in zip(a['points'],pts)if 0<=x<768 and 0<=y<448}
   if len(p)>=4:
    assert cv2.imwrite(str(dest/f'key{idx}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,94])
    records.append(dict(frame='key'+str(idx),points=p,check=quality))
  if len(seen)>=100:break
 tb=str(s.time_base);c.close()
 out.write_text(json.dumps(dict(id=a['id'],n=m['frame_count'],sampled=sorted(seen),unit='PTS',timebase=tb,records=records)))
 print(i,len(seen),len(records),a['title'],flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(6)as pool:
  results=[pool.submit(extract,a)for a in rows if a['kind']=='full'and a['split']=='train' and use_pts[a['id']]]
  for f in results:
   f.result()
 print('done')
