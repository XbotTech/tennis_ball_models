from pathlib import Path
from tempfile import TemporaryDirectory
import json,os,sys
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base),str(base/'train'),str(base/'evaluation')]
from paths import EXPERIMENTS,MODELS,ULTRALYTICS
sys.path.insert(0,str(ULTRALYTICS))
from ultralytics import YOLO
import torch
torch.set_num_threads(2)
os.chdir(EXPERIMENTS/'20261216')
import fit,video_fit,rank
class Anchors:
 labels=list(Path("dataset/labels/train").glob("*.txt"))
 def __len__(self):return len(self.labels)
with TemporaryDirectory() as tmp:
    r=video_fit.Replay(Anchors(),8,Path(tmp))
    for a in ('sampling.json','schedule.json'):
        assert json.load(open(Path(tmp)/a))==json.load(open(Path('jobs/temporal')/a)),a
    assert len(r)==2365
    print('sampling verified')
for m in [MODELS/'yolo26m-pose.pt',Path('seed38.pt'),rank.weights('vepoch7'),MODELS/'court_best.pt']:
    model=YOLO(str(m),task='pose')
    print('load ok',m)
