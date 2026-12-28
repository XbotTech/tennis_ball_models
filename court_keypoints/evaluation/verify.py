from evaluate import *
from mirror import merge
def verify(tag):
 opts=ort.SessionOptions();opts.intra_op_num_threads=5;opts.inter_op_num_threads=1
 name=TENNIS_BALL/'models/court_pose_768x448.onnx'if tag=='old' else (MODELS/'court_best.onnx' if tag=='court_best' else Path(tag+'.onnx'))
 ss=ort.InferenceSession(str(name),opts,providers=['CPUExecutionProvider'])
 print(ss.get_providers(),flush=True)
 items=json.load(open('holdout.json'))
 normal=[];flip=[]
 for a in items:
  x=det.preprocess(cv2.imread(a['file']))[0]
  def get(z):
   y=ss.run(None,{ss.get_inputs()[0].name:np.ascontiguousarray(z)})[0][0]
   return unpack(a,y)
  left=get(x);normal.append(score(a,left))
  if tag!='old' and os.getenv('FLIP')=='1':flip.append(score(a,merge(left,get(x[:,:,:,::-1]))))
 for k,rs in [(tag,normal),(tag+'_mirror',flip)]:
  if not rs:continue
  ms={group:summary([a for a in rs if a['kind']==group])for group in ('tsm','full')}
  for g,m in ms.items():print(k,g,m['images'],m['missing'],m['gross'],round(m['at6']['f1']*100,3))
  json.dump(dict(scores=ms,records=rs),open('holdout_'+k+'.json','w'),ensure_ascii=False,indent=2)
if __name__=='__main__':
 for tag in sys.argv[1:]:verify(tag)
