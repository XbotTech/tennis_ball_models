"""Read-only consistency checks for the reviewed dataset and model release."""
from pathlib import Path
from collections import Counter
import json,hashlib,subprocess,sys
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base))
from paths import DATA,EXPERIMENTS,MODELS,ROOT
exp=EXPERIMENTS/'20261216'
def read(p):return json.loads(p.read_bytes())
def main():
    print('Using',ROOT)
    subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=MODELS,check=True)
    rows=read(exp/'snapshot.json')
    assert Counter(r['split'] for r in rows)==dict(train=678,val=54,monitor=40)
    assert sum(len(r['points']) for r in rows)==11862
    live={p.stem:read(p)['points'] for p in (DATA/'annotations').glob('*.json')}
    gt={r['name']:r['points'] for r in rows}
    changes=sum(gt.get(k,{})!=live.get(k,{}) for k in set(gt)|set(live))
    print('GT files',len(live),'valid',sum(bool(v) for v in live.values()),'changed vs 20261216',changes)
    known={};n=0
    for r in rows:
        assert hashlib.sha256(Path(r['file']).read_bytes()).hexdigest()==r['sha'],r['name']
        assert known.setdefault(r['sha'],r['split'])==r['split']
        if r['split']!='train':continue
        path=exp/'temporal'/str(r['n'])/'frames.json'
        if not path.exists():
            assert r['title'].startswith('commons_')
            continue
        d=read(path)
        assert d['id']==r['id']
        for item in d['records']:
            assert (path.parent/(str(item['frame'])+'.jpg')).stat().st_size>0
            n+=1
    assert n==43783,n
    for group,count in {'train':875,'val':54,'monitor':40}.items():
        images={p.stem for p in (exp/'dataset/images'/group).glob('*.jpg')}
        labels={p.stem for p in (exp/'dataset/labels'/group).glob('*.txt')}
        assert images==labels and len(labels)==count,group
    print('Verified',len(rows),'source images,',n,'temporal samples and 969 YOLO pairs')
if __name__=='__main__':main()
