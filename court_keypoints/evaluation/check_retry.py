from evaluate import *
from paths import MODELS
from court_retry import repair
items=[a for a in json.load(open('holdout.json')) if a['kind']=='full']
opt=ort.SessionOptions();opt.intra_op_num_threads=5;opt.inter_op_num_threads=1
ss=ort.InferenceSession(str(MODELS/'court_best.onnx'),opt,providers=['CPUExecutionProvider'])
normal=[];retry=[]
for a in items:
 x=det.preprocess(cv2.imread(a['file']))[0]
 p=unpack(a,ss.run(None,{ss.get_inputs()[0].name:x})[0][0]);q=repair(p)
 normal.append(score(a,p));retry.append(score(a,q))
print('changed',sum(a!=b for a,b in zip(normal,retry)))
print(summary(normal));print(summary(retry))
json.dump(dict(before=summary(normal),after=summary(retry),records=retry),open('holdout_retry.json','w'),indent=2,ensure_ascii=False)
