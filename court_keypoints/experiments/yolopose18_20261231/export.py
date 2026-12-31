import sys,torch,onnx
from ultralytics import YOLO
torch.set_num_threads(3)
net=YOLO(sys.argv[1],task='pose')
assert net.names=={i:f'point_{i+1}' for i in range(18)}
path=net.export(format='onnx',imgsz=[448,768],device='cpu',batch=1,dynamic=False,simplify=False,opset=17,nms=False)
onnx.checker.check_model(path)
