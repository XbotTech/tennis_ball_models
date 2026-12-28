import os,sys,ctypes,shutil
os.environ['YOLO_OFFLINE']='true'
from rank import weights
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer
import torch,onnx
torch.set_num_threads(4)
if __name__=='__main__':
 tag=sys.argv[1];name=sys.argv[2]
 strip_optimizer(str(weights(tag)),str(name+'.pt'))
 model=YOLO(name+'.pt',task='pose')
 model.export(format='onnx',imgsz=[448,768],device='cpu',batch=1,dynamic=False,simplify=False,opset=17,nms=False)
 o=onnx.load(name+'.onnx');onnx.checker.check_model(o)
 print(tag,name,[d.dim_value for d in o.graph.input[0].type.tensor_type.shape.dim],[d.dim_value for d in o.graph.output[0].type.tensor_type.shape.dim])
 open(name+'.source','w').write(str(weights(tag))+'\n')
