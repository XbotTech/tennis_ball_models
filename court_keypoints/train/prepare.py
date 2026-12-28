import json,cv2,numpy as np,hashlib,collections,yaml,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import DATA
C=DATA
H=K=C/'sources'
if (Path('snapshot.json').exists() or Path('dataset').exists()):
 raise FileExistsError('请指定新的实验目录，不能覆盖已有快照')
def read(p):return json.loads(Path(p).read_text())
def save(p,a):Path(p).write_text(json.dumps(a,ensure_ascii=False,indent=2))
pre={x['name']:x for x in read(H/'prelabels.json')}
source={x['id']:x for x in read(H/'templates.json')}
restore=read(H/'restore.json')
old={x['name']:x for x in restore['entries']}
legacy=read(K/'conversion_report.json')['splits']
files=sorted((C/'annotations').glob('*.json'))
dest=Path('annotations');dest.mkdir()
for p in files:(dest/p.name).write_bytes(p.read_bytes())
if files!=sorted((C/'annotations').glob('*.json')) or any((dest/p.name).read_bytes()!=p.read_bytes() for p in files):
 raise RuntimeError('准备过程中网页标注发生变化，请使用新实验名重新准备')
paths=sorted(dest.glob('*.json'))
def get(p):
 a=read(p);name=p.stem
 if not a['points']:return None
 meta=pre.get(name,{});vid=meta.get('id',name)
 rec=source.get(vid,{})
 orig=old.get(name,{});file=orig.get('source',name)
 prior='train' if file in legacy['train'] else 'val' if file in legacy['val'] else 'other'
 split=rec.get('split','monitor' if prior=='val' else 'train')
 kind=rec.get('kind','aux')
 path=C/'images'/name
 if not path.is_file():path=C/'images_legacy'/file
 path=path.resolve()
 sha=hashlib.sha256(path.read_bytes()).hexdigest()
 if orig:assert orig['sha256']==sha,name
 w,h=a['width'],a['height']
 pts={int(k):[x,y]for k,(x,y) in a['points'].items()}
 assert all(1<=k<=16 and 0<=x<w and 0<=y<h for k,(x,y)in pts.items()),name
 return dict(name=name,id=vid,title=rec.get('name',file),kind=kind,split=split,prior=prior,file=str(path),sha=sha,wh=[w,h],points=pts,idx=meta.get('i'),changed=bool(meta and meta['points']!=a['points']),time=a.get('updated_at'))
rows=list(filter(None,map(get,paths)))
assert rows and len({x['id']for x in rows})==len(rows)
if set(source)!={a['id'] for a in rows if a['kind'] in ('tsm','full')}:
 raise ValueError('主视频列表与已审核的划分不一致，请核实 templates.json')
if any(a['name'] not in old and a['name'] not in pre and a['id'] not in source for a in rows):
 raise ValueError('存在未登记来源的图片，请先确认所属视频与数据划分')
assert not ({x['sha']for x in rows if x['split']=='train'}&{x['sha']for x in rows if x['split']!='train'})
for n,x in enumerate(rows):x['n']=n
save('snapshot.json',rows)
print(collections.Counter((x['kind'],x['split'],x['prior'])for x in rows))
print(sum(len(x['points']) for x in rows))
for tag in ['train','val','monitor']:
 for typ in ('images','labels'):(Path('dataset')/typ/tag).mkdir(parents=True,exist_ok=True)
flip=[0,2,1,4,3,6,5,8,7,10,9,12,11,13,14,16,15]
def make(a):
 im=cv2.imread(a['file']);w,h=a['wh'];assert im.shape[:2]==(h,w),a['file']
 scale=min(768/w,448/h);nw,nh=round(w*scale),round(h*scale)
 im=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)
 left,top=(768-nw)//2,(448-nh)//2
 im=cv2.copyMakeBorder(im,top,448-nh-top,left,768-nw-left,cv2.BORDER_CONSTANT,value=(114,114,114))
 split=a['split']
 copies=1 if split!='train' or not a['idx'] else (6 if a['kind']=='full' else 2)
 for repeat in range(copies):
  mir=repeat%2
  stem=f"{a['n']:04d}_{repeat}"
  ip=Path('dataset/images')/split/(stem+'.jpg')
  lp=Path('dataset/labels')/split/(stem+'.txt')
  if repeat<2:assert cv2.imwrite(str(ip),cv2.flip(im,1) if mir else im,[cv2.IMWRITE_JPEG_QUALITY,97])
  elif not ip.exists():os.link(ip.with_name(f"{a['n']:04d}_{mir}.jpg"),ip)
  lines=[]
  for k,(x,y) in a['points'].items():
   x=x*scale+left;y=y*scale+top
   if mir:x=768-x;k=flip[k]
   x0=max(0,x-12);x1=min(768,x+12);y0=max(0,y-12);y1=min(448,y+12)
   lines.append(f"{k-1} {(x0+x1)/1536} {(y0+y1)/896} {(x1-x0)/768} {(y1-y0)/448} {x/768} {y/448} 2")
  lp.write_text('\n'.join(lines)+'\n')
with ThreadPoolExecutor(5) as pool:list(pool.map(make,rows))
cfg=yaml.safe_load((H/'base.yaml').read_text());cfg['path']=str(Path('dataset').resolve())
Path('data.yaml').write_text(yaml.safe_dump(cfg))
print('ready',len(list(Path('dataset/images/train').glob('*.jpg'))))
