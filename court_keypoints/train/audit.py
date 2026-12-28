from sample import *
from collections import Counter
totals=Counter();frames=[];records=[]
for a in rows:
 if a['split']!='train':continue
 p=Path('temporal')/str(a['n'])/'frames.json'
 if not p.exists():
  assert a['title'].startswith('commons_'),a['title']
  continue
 d=read(p);k=a['kind'];assert d['id']==a['id']
 nums=[x['check'][1]for x in d['records']]
 for name,c in [('images',1),('sampled',len(d['sampled'])),('kept',len(nums)),('shift',sum(x>=.4 for x in nums)),('short',int(d['n']<100))]:
  totals[k+'_'+name]+=c
 records.append(dict(id=a['id'],kind=k,source=a['title'],frames=d['n'],n=len(d['sampled']),kept=len(nums),motion=max(nums,default=None)))
 if k!='full' or not nums:continue
 ref=resize(cv2.imread(a['file']))[0];peak=max(d['records'],key=lambda x:x['check'][1])
 im=cv2.imread(str(p.parent/(str(peak['frame'])+'.jpg')))
 for key,point in peak['points'].items():
  x,y=map(round,point)
  cv2.circle(im,(x,y),4,(45,255,75),-1)
  cv2.putText(im,key,(x+5,y),0,.55,(30,245,255),1,cv2.LINE_AA)
 cv2.rectangle(im,(0,0),(370,32),(10,20,20),-1)
 cv2.putText(im,str(a['idx'])+'   '+str(len(nums))+'/100     '+str(round(max(nums),2))+' px',(4,22),0,.7,(242,242,242),1,cv2.LINE_AA)
 frames.append(cv2.resize(im,(440,257)))
print(dict(totals));Path('sampling_audit.json').write_text(json.dumps(dict(totals=totals,videos=records),ensure_ascii=False,indent=2))
while len(frames)%3:frames.append(frames[-1]*0)
cv2.imwrite('sample_cases.jpg',np.vstack([np.hstack(frames[i:i+3])for i in range(0,len(frames),3)]))
